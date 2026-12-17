import argparse
from collections.abc import Iterable
from contextlib import suppress
from dataclasses import dataclass
import os
from pathlib import Path
import queue
import re
import subprocess
import sys
import threading
import time
import traceback
import chess
import torch
from engine.inference import cpu_batches
from model.checkpoint import latest_checkpoint, load_model, served_value_sharpness
from engine.engine_search import (ADVANCE_THREADS, CACHE_POSITIONS, ENGINE_FP16_BLOCKS, ENGINE_PRECISION, GC_THREADS, LEAVES, PRECISIONS,
                                  SMART_PRUNING_FACTOR, UNLIMITED, EngineSearch, SearchGivenUp, SearchReport, engine_network, engine_networks,
                                  engine_search_settings, parse_changes, score_to_centipawns)
from engine.mcts import SIMULATIONS
from engine.tablebase import (MOST_PIECES, TABLE_SETS, TABLEBASE_PIECES, found_tables, most_pieces, open_tablebase, open_tablebase_path, path_folders,
                              tablebase_path)

ENGINE_NAME = "Fry"
REPOSITORY = Path(__file__).resolve().parent.parent

MOVE_OVERHEAD_SECONDS = 0.02

#--fit-memory sizes the cache and the tree's limit to the machine. A tournament's machine runs two engines: each takes MEMORY_SHARE of
#its memory, which leaves a fifth to the system and the tables' page cache (of TCEC's 768 GiB, 307: an engine may use 320 there)
MEMORY_SHARE = 0.4
#the cache's most positions (a game's searches gained nothing past it) and the most of the engine's memory it takes
FITTED_CACHE_POSITIONS = 200_000_000
FITTED_CACHE_SHARE = 0.2
#a cached position's bytes: room for 40 priors, and a 25 byte entry in a table at least 7/16 full
CACHE_POSITION_BYTES = 220
#what the process holds besides the cache and the tree, in MB: python and torch, and each gpu's context and buffers
PROCESS_MB, PROCESS_MB_A_GPU = 4000, 1500
#a tree at its limit with the copy a kept tree is made into beside it, in limits: on several gpus the compaction stops at half a
#limit more, one gpu's tree is copied whole
TREE_PEAK_SEVERAL_GPUS, TREE_PEAK_ONE_GPU = 1.5, 2.0
#a machine too small for this much tree is not fitted: it keeps the defaults
LEAST_FITTED_TREE_MB = 1000
CONTAINER_LIMIT_FILES = ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes")

#the least of memory_bytes and the limits in limit_files (a container's): a file that is not there or says "max" sets none
def memory_within_limits(memory_bytes: int, limit_files: Iterable[str]) -> int:
    for limit_file in limit_files:
        with suppress(OSError, ValueError):
            memory_bytes = min(memory_bytes, int(Path(limit_file).read_text()))
    return memory_bytes

#the memory this process may use, in MB: the machine's, or its container's limit if that is less. None where it cannot be read (windows)
def machine_memory_mb() -> int | None:
    try:
        memory_bytes = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        return None
    return memory_within_limits(memory_bytes, CONTAINER_LIMIT_FILES) // 1_000_000

#(CachePositions, RamLimitMb) for an engine on `gpus` gpus of a machine with memory_mb of memory, None for a machine too small. The
#engine takes MEMORY_SHARE of it: the cache is cache_positions if given, else what helps of FITTED_CACHE_SHARE of that; the tree's limit
#is what the rest allows its peak
def fitted_memory(memory_mb: int, gpus: int, cache_positions: int | None = None) -> tuple[int, int] | None:
    engine_mb = MEMORY_SHARE * memory_mb
    if cache_positions is None:
        fitting = int(FITTED_CACHE_SHARE * engine_mb * 1_000_000 / CACHE_POSITION_BYTES)
        cache_positions = min(FITTED_CACHE_POSITIONS, fitting // 1_000_000 * 1_000_000)
    cache_mb = cache_positions * CACHE_POSITION_BYTES / 1_000_000
    peak = TREE_PEAK_SEVERAL_GPUS if gpus > 1 else TREE_PEAK_ONE_GPU
    tree_mb = int((engine_mb - cache_mb - PROCESS_MB - PROCESS_MB_A_GPU * gpus) / peak) // 1000 * 1000
    return (cache_positions, tree_mb) if tree_mb >= LEAST_FITTED_TREE_MB else None

def engine_version() -> str:
    version = re.search(r'^version = "([^"]+)"', (REPOSITORY / "pyproject.toml").read_text(), re.MULTILINE).group(1)
    try:
        #git gets no stdin: given the gui's pipe it waits on it
        commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPOSITORY, stdin=subprocess.DEVNULL, capture_output=True, text=True,
                                timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        commit = ""
    return f"{version}-{commit}" if commit else version

def parse_gpus(text: str) -> list[int]:
    if text == "all":
        count = torch.cuda.device_count()
        if not count:
            raise ValueError("there is no cuda device")
        return list(range(count))
    devices = [int(device) for device in text.split(",")]
    if min(devices) < 0 or len(set(devices)) < len(devices):
        raise ValueError(f"{text} is not a list of different cuda devices")
    return devices

#argparse shows an ArgumentTypeError's message but not a ValueError's. "all" with no cuda device is no devices here, not an error: the engine
#still answers uci (a tournament's build asks its name where the gpus are not given to it) and fails when it is to load
def gpus_argument(text: str) -> list[int]:
    if text == "all" and not torch.cuda.device_count():
        return []
    try:
        return parse_gpus(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from error

GO_NUMBERS = ("wtime", "btime", "winc", "binc", "movestogo", "movetime", "nodes", "depth", "mate")
#with wtime/btime and no movestogo, the game is planned to last this many moves a man above the two kings
MOVES_PER_MAN = 1.5
LEAST_MOVES_LEFT = 10
#a move's weight by the men on the board, kings included: (fewest, most, weight)
PHASE_WEIGHTS = ((26, 32, 0.85), (16, 25, 1.25), (10, 15, 1.0), (3, 9, 0.8))
RESERVE_SECONDS = 1.0
#a search whose score falls may run on by up to MOST_EXTENSION shares (Clock.share), never past MOST_OF_THE_TIME_LEFT_EXTENDED of the time left
MOST_EXTENSION = 2.0
MOST_OF_THE_TIME_LEFT_EXTENDED = 1 / 3
#the game's first search gets FIRST_MOVE_BONUS shares more, and BOOK_PLY_BONUS more for each ply played before it up to MOST_BOOK_PLIES (lc0's
#legacy clock: 1.8 and 0.25). It is the one search with no kept tree, and a kept tree is about half of a later search's root visits: at the
#CCC Leela gave its first search 20 s of 180 and for five moves searched trees 2.6 times the engine's. A multiple of the share, so it follows
#the time control: 18 s allotted at 3+2 (13 used in its CCC games played again on paper), 6 at 60+0.6
FIRST_MOVE_BONUS = 2.0
BOOK_PLY_BONUS = 0.0
MOST_BOOK_PLIES = 12
#the game's first searches get EARLY_SHARE times their share. At the CCC (3+2) the engine had spent 48 s by its tenth move after the book
#where Leela had spent 75 and the alpha-beta engines 90; of its six clear mistakes there a search twice as long avoided three and one
#four times as long five. Twice the share spent 90 s by the tenth move and left 46 s after the thirtieth where Leela keeps 58 to 91: in
#the games played again with it the engine held worse positions to move 45 and then lost them to single moves made on the increment. With
#1.5 its games against Leela, played again on paper, spend 72 s by the tenth move and keep 91 s after the twentieth and 56 after the
#thirtieth, which is Leela's own use of the clock there
EARLY_SEARCHES, EARLY_SHARE = 10, 1.5

#depth and mate are read only to flag a value that is not whole; the search ignores them, as searchmoves
def go_numbers(arguments: list[str]) -> tuple[dict[str, int], list[str]]:
    numbers, bad = {}, []
    for key, value in zip(arguments, arguments[1:]):
        if key in GO_NUMBERS:
            try:
                numbers[key] = int(value)
            except ValueError:
                bad.append(f"{key} {value}")
    return numbers, bad

def phase_weight(men: int) -> float:
    return next((weight for fewest, most, weight in PHASE_WEIGHTS if fewest <= men <= most), 1.0)

#one lock: print writes a line and its newline apart, and the reader thread sends readyok during a search; flushed, as the gui reads a pipe
SENDING = threading.Lock()

def send(line: str) -> None:
    with SENDING:
        print(line, flush=True)

#shakmaty's (the rust search's) limit that python-chess's status leaves out: a side's pawns plus its pieces beyond the start's are at most 8
def standard_material(board: chess.Board, color: chess.Color) -> bool:
    ours = board.occupied_co[color]
    at_the_start = ((board.queens, 1), (board.rooks, 2), (board.knights, 2), (board.bishops & chess.BB_LIGHT_SQUARES, 1),
                    (board.bishops & chess.BB_DARK_SQUARES, 1))
    promoted = sum(max(0, chess.popcount(pieces & ours) - start) for pieces, start in at_the_start)
    return chess.popcount(board.pawns & ours) + promoted <= 8

def parse_position(arguments: list[str]) -> chess.Board:
    moves_index = arguments.index("moves") if "moves" in arguments else len(arguments)
    setup, moves = arguments[:moves_index], arguments[moves_index + 1:]

    if setup[:1] == ["startpos"]:
        board = chess.Board()
    elif setup[:1] == ["fen"]:
        board = chess.Board(" ".join(setup[1:]))
        #python-chess cleans bad castling rights and en passant squares in fen(), which is what the rust search gets
        refused = board.status() & ~(chess.STATUS_BAD_CASTLING_RIGHTS | chess.STATUS_INVALID_EP_SQUARE)
        if refused or not all(standard_material(board, color) for color in chess.COLORS):
            raise ValueError(f"not a position the search can play: {board.fen()}")
    else:
        raise ValueError(f"unknown position: {' '.join(arguments)}")

    for uci_move in moves:
        move = board.parse_uci(uci_move)
        if not move:
            raise ValueError(f"a null move ({uci_move}) in {board.fen()}")
        board.push(move)

    return board

#score_to_centipawns' centipawns from which the engine won half its games with an engine of its strength, and lost half from as many
#behind (473 games with lc0's BT4 at 60+0.6, the score of each move against its game's result)
EVEN_WIN_CENTIPAWNS = 250

#the gui's centipawns: 100 are a position won half the time, as Stockfish and lc0 show theirs (a gui sets them beside the opponent's, and
#adjudicates on both). The clock's falling scores stay score_to_centipawns'
def shown_centipawns(score: float) -> int:
    return round(score_to_centipawns(score) * 100 / EVEN_WIN_CENTIPAWNS)

#depth is the length of the expected line: cutechess keeps score, depth and time in the pgn. As lc0's, nodes are the root's visits, those of a kept tree
#included, nps the speed of this search's own, and tbhits its own
def info_line(report: SearchReport, seconds: float) -> str:
    nps = round((report.simulations - report.reused) / max(seconds, 1e-3))
    return (f"info depth {len(report.line)} nodes {report.simulations} time {round(seconds * 1000)} nps {nps} tbhits {report.tablebase_hits} "
            f"score cp {shown_centipawns(report.score)} pv {' '.join(move.uci() for move in report.line)}")

#a new game needs a new Clock
class Clock:
    def __init__(self, moves_per_man: float = MOVES_PER_MAN, least_moves_left: int = LEAST_MOVES_LEFT, reserve_seconds: float = RESERVE_SECONDS,
                 first_move_bonus: float = FIRST_MOVE_BONUS, book_ply_bonus: float = BOOK_PLY_BONUS,
                 move_overhead_seconds: float = MOVE_OVERHEAD_SECONDS, early_searches: int = EARLY_SEARCHES, early_share: float = EARLY_SHARE):
        self.moves_per_man, self.least_moves_left, self.reserve_seconds = moves_per_man, least_moves_left, reserve_seconds
        self.first_move_bonus, self.book_ply_bonus = first_move_bonus, book_ply_bonus
        self.move_overhead_seconds = move_overhead_seconds
        self.early_searches, self.early_share = early_searches, early_share
        self.searches = 0 #those on the clock so far in this game
        self.saved = 0.0 #the bank: seconds given to earlier searches and not used
        self.allotted: float | None = None
        self.share = 0.0 #the move's share of the time left, increment included
        self.last_score: int | None = None #centipawns for us
        #(last_score, the seconds this search may add if its score falls below it), None off the clock
        self.extension: tuple[int, float] | None = None

    #(simulations, seconds) for a search of `board`, each None when go does not set it; a go with neither runs `simulations`
    def limits(self, arguments: list[str], board: chess.Board, simulations: int) -> tuple[int | None, float | None]:
        numbers, _ = go_numbers(arguments)
        time_left, increment = ("wtime", "winc") if board.turn == chess.WHITE else ("btime", "binc")
        seconds = self.allotted = self.extension = None
        if "movetime" in numbers:
            seconds = max(0.0, numbers["movetime"] / 1000 - self.move_overhead_seconds)
        elif time_left in numbers:
            seconds_left = numbers[time_left] / 1000 - self.move_overhead_seconds
            bonus = self.early_share if self.searches < self.early_searches else 1.0
            if self.searches == 0:
                bonus += self.first_move_bonus + self.book_ply_bonus * min(MOST_BOOK_PLIES, board.ply())
            self.searches += 1
            seconds = self.allotted = self.seconds_for_move(seconds_left, numbers.get(increment, 0) / 1000, numbers.get("movestogo"),
                                                            chess.popcount(board.occupied), bonus)
            if self.last_score is not None:
                self.extension = (self.last_score, self.extra_seconds(seconds_left))
        #go nodes 0 plays at once on the root's one simulation, as lc0 does; Searches.start takes at most UNLIMITED
        nodes = min(UNLIMITED, max(1, numbers["nodes"])) if "nodes" in numbers else None
        if nodes is None and seconds is None:
            nodes = simulations
        return nodes, seconds

    def seconds_for_move(self, time_left: float, increment: float, moves_to_go: int | None, men: int, bonus: float = 1.0) -> float:
        spare = max(0.0, time_left - self.reserve_seconds)
        self.saved = min(self.saved, spare)
        #the bank goes into this move, so the moves after are planned without it
        weight = 1.0 if moves_to_go else phase_weight(men)
        weighted_left = moves_to_go or max(self.least_moves_left * weight, sum(self.moves_per_man * phase_weight(k) for k in range(3, men + 1)))
        share = self.share = (spare - self.saved) * weight / weighted_left + increment
        own = share * bonus
        seconds = max(0.0, min(own + self.saved, spare))
        #the bank pays for what the move gets beyond its share and bonus
        self.saved -= max(0.0, seconds - own)
        return seconds

    def extra_seconds(self, time_left: float) -> float:
        return max(0.0, min(MOST_EXTENSION * self.share, (time_left - self.reserve_seconds) * MOST_OF_THE_TIME_LEFT_EXTENDED - (self.allotted or 0.0)))

    def searched(self, seconds: float, score: int) -> None:
        if self.allotted:
            self.saved = max(0.0, self.saved + self.allotted - seconds)
        self.last_score = score

def advance_after(player, board: chess.Board, move: chess.Move) -> None:
    if isinstance(player, EngineSearch):
        played = board.copy()
        played.push(move)
        player.advance(played)

#engine_networks on the gpus that work, and those: a gpu whose network cannot be built is left out and the gui told, unless none can be built
def working_networks(checkpoint_path: Path, leaves: int, precision: str, fp16_blocks: int, gpus: list[int]) -> tuple[list, list[int]]:
    #on several gpus the networks wait asleep (inference.GraphedBatches' blocking_wait) where each thread would spin a core
    try:
        return engine_networks(checkpoint_path, leaves, precision, fp16_blocks, gpus, len(gpus) > 1), gpus
    except Exception as error:
        if len(gpus) == 1:
            raise
        failed = error
    networks, working = [], []
    for device in gpus:
        try:
            networks += engine_networks(checkpoint_path, leaves, precision, fp16_blocks, [device], True)
            working.append(device)
        except Exception as error:
            send(f"info string gpu {device} failed ({error!r}): searching without it")
    if not networks:
        raise failed
    return networks, working

#the settings SearchSettings can change, as it takes them
def settings_text(settings: dict) -> str:
    shown = {name: value for name, value in sorted(settings.items()) if type(value) in (bool, int, float)}
    return ",".join(f"{name}={str(value).lower() if type(value) is bool else value}" for name, value in shown.items())

#tells the gui what the player searches with, for its log: a wrong SyzygyPath, a missing gpu or a SearchSettings the gui cut short shows here
def tell_loaded(player: EngineSearch, where: str, search_options: dict) -> EngineSearch:
    pieces, limit = search_options.get("tablebase_pieces", TABLEBASE_PIECES), search_options.get("memory_limit_mb", 0)
    if player.tablebase is None:
        tables = "no tables"
    else:
        found = found_tables(path_folders(search_options.get("syzygy_path") or tablebase_path(pieces)))
        tables = f"{len(found['rtbw'])} wdl and {len(found['rtbz'])} dtz tables, used up to {pieces} pieces"
    pruning = f"smart pruning factor {player.smart_pruning_factor}" if player.smart_pruning else "no smart pruning"
    send(f"info string {ENGINE_NAME} on {where}; {tables}; {f'tree limit {limit} MB' if limit else 'no tree limit'}; "
         f"cache {search_options.get('cache_positions', CACHE_POSITIONS)} positions; {pruning}; search {settings_text(player.search_settings)}")
    return player

#what a load leaves the searches built on it: the network (one, or a list of several gpus'), its leaves a round, where it runs for the
#gui's log, and the value sharpness the checkpoint is served at (None for the engine's)
@dataclass
class Networks:
    network: object
    leaves: int
    where: str
    value_sharpness: float | None = None
    #for a load on several gpus: the gpu of each of its networks, and how many gpus were asked for
    gpus: list[int] | None = None
    asked: int = 0

def load_networks(checkpoint_path: Path, gpu: bool, leaves: int, precision: str, fp16_blocks: int, gpus: list[int] | None = None) -> Networks:
    if not gpu:
        return Networks(cpu_batches(load_model(checkpoint_path, torch.device("cpu"))), 1, "the cpu")
    sharpness = served_value_sharpness(checkpoint_path)
    if gpus is None:
        return Networks(engine_network(checkpoint_path, leaves, precision, fp16_blocks), leaves, "one gpu", sharpness)
    network, working = working_networks(checkpoint_path, leaves, precision, fp16_blocks, gpus)
    return Networks(network, leaves, gpus_where(working, len(gpus)), sharpness, working, len(gpus))

#where a load on several gpus runs, for the gui's log: the gpus its networks are on, and how many were asked for when that is more
def gpus_where(working: list[int], asked: int) -> str:
    count = f"{len(working)}" if len(working) == asked else f"{len(working)} of {asked}"
    return f"{count} gpus ({','.join(map(str, working))})"

#the networks a search that failed with `error` leaves for the next player: the load's, less those the search can no longer use
#(EngineSearch.networks_after); None, to load them all again, if it left none or there was no player
def networks_left(networks: Networks | None, player, error: BaseException) -> Networks | None:
    if networks is None or not isinstance(player, EngineSearch):
        return None
    left = player.networks_after(error)
    if len(left) == len(player.networks):
        return networks
    if not left or networks.gpus is None:
        return None
    gpus = [gpu for gpu, network in zip(networks.gpus, networks.network) if any(network is kept for kept in left)]
    return Networks(left, networks.leaves, gpus_where(gpus, networks.asked), networks.value_sharpness, gpus, networks.asked)

#a search given up as stuck keeps its tree and cache for the rest of the process (RoundLoop.abandon): each one halves the tree limit and the
#cache of the players built after it, so that all of them together take at most about twice what one may
def after_given_up(search_options: dict, given_up: int) -> dict:
    return {name: search_options[name] >> given_up for name in ("cache_positions", "memory_limit_mb")}

#a search on a load's networks, the gui told of it; search_options are EngineSearch's keyword arguments
def build_player(networks: Networks, tablebase: bool, search_options: dict) -> EngineSearch:
    #the checkpoint's own value sharpness replaces the engine's default; one given by the command line or SearchSettings wins over both
    if networks.value_sharpness is not None:
        search_options = {**search_options, "settings": {"value_sharpness": networks.value_sharpness, **search_options.get("settings", {})}}
    player = EngineSearch(networks.network, networks.leaves, use_tablebase=tablebase, **search_options)
    return tell_loaded(player, networks.where, search_options)


#a go as the reader saw it, received when it came (the gui times the move from then). stop is set by stop, quit and the input's end (for a go
#that waits for a stop: until_stop)
class Go:
    def __init__(self, arguments: list[str], received: float, until_stop: bool):
        self.arguments, self.received, self.until_stop = arguments, received, until_stop
        self.stop = threading.Event()

#stdin is read on a thread of its own, so that stop, isready and quit reach the engine while it searches; the main thread takes the other
#commands in order (next). While the command queued last is an unfinished go, the reader answers isready itself
class Commands:
    def __init__(self, lines: Iterable[str], infinite_until_stop: bool):
        self.infinite_until_stop = infinite_until_stop
        self.lock = threading.Lock()
        self.unfinished: list[Go] = []
        self.last_go: Go | None = None #the command queued last, if it was a go
        self.queued: queue.Queue = queue.Queue()
        threading.Thread(target=self.read, args=(lines,), daemon=True).start()

    def read(self, lines: Iterable[str]) -> None:
        try:
            for line in lines:
                self.receive(line.split(), time.perf_counter())
        finally:
            with self.lock:
                for go in self.unfinished:
                    if go.until_stop:
                        go.stop.set()
            self.queued.put(None)

    def receive(self, words: list[str], received: float) -> None:
        if not words:
            return
        command, arguments = words[0], words[1:]
        with self.lock:
            if command == "isready" and self.last_go in self.unfinished:
                send("readyok")
            elif command == "stop":
                for go in self.unfinished:
                    go.stop.set()
            else:
                self.last_go = Go(arguments, received, self.infinite_until_stop and "infinite" in arguments) if command == "go" else None
                if self.last_go is not None:
                    self.unfinished.append(self.last_go)
                if command == "quit":
                    for go in self.unfinished:
                        go.stop.set()
                self.queued.put((command, arguments, self.last_go))

    #(command, arguments, its Go for a go), None once the input has ended
    def next(self) -> tuple[str, list[str], Go | None] | None:
        return self.queued.get()

    def finished(self, go: Go) -> None:
        with self.lock:
            self.unfinished.remove(go)

#setoption's whole number options, (lowest, highest); MoveOverhead is in ms, RamLimitMb in MB
SPIN_OPTIONS = {"SyzygyProbeLimit": (min(table_set.pieces for table_set in TABLE_SETS), max(table_set.pieces for table_set in TABLE_SETS)),
                "MoveOverhead": (0, 5000), "CachePositions": (0, 1_000_000_000), "RamLimitMb": (0, 100_000_000), "AdvanceThreads": (0, 256),
                "GcThreads": (0, 64), "Leaves": (1, 1024)}
#setoption's decimal options, as strings since uci has no decimal type, (lowest, highest); SmartPruningFactor 0 is no smart pruning
DECIMAL_OPTIONS = {"SmartPruningFactor": (0.0, 100.0), "FirstMoveBonus": (0.0, 100.0), "BookPlyBonus": (0.0, 100.0)}
GPU_OPTIONS = ("GPUs", "Leaves", "SmartPruningFactor")

#setoption's "name <name> value <value>", each of any number of words (a path may hold spaces)
def option_name_and_value(arguments: list[str]) -> tuple[str, str]:
    value_at = arguments.index("value") if "value" in arguments else len(arguments)
    return " ".join(arguments[1:value_at]), " ".join(arguments[value_at + 1:])

#the uci options, the command line's choices their defaults (<empty> goes back to the command line's). SyzygyPath: folders of tables, os.pathsep
#between them. SearchSettings: --search-settings' "name=value,..." as changes over the command line's. memory_mb: the machine's memory
#(--fit-memory), which CachePositions and RamLimitMb are fitted to until they are set
class Options:
    def __init__(self, tablebase: bool, tablebase_pieces: int, gpu: bool = False, gpus: list[int] | None = None, leaves: int = LEAVES,
                 search_options: dict | None = None, clock_options: dict | None = None, memory_mb: int | None = None):
        search_options, clock_options = search_options or {}, clock_options or {}
        self.tablebase, self.default_pieces = tablebase, tablebase_pieces
        self.syzygy_path: str | None = None #None for the command line's tables
        self.tablebase_pieces = tablebase_pieces
        self.probe_limit: int | None = None #None for SyzygyProbeLimit's default
        self.move_overhead_seconds = MOVE_OVERHEAD_SECONDS
        self.memory_mb = memory_mb
        self.cache_positions: int | None = None #None for memory()'s
        self.ram_limit_mb: int | None = None
        self.advance_threads = ADVANCE_THREADS
        self.gc_threads = GC_THREADS
        self.gpu, self.command_line_gpus, self.gpus, self.leaves = gpu, gpus, gpus, leaves
        self.command_line_settings = search_options.get("settings", {})
        self.settings: dict | None = None #None for the command line's alone
        self.command_line_factor = search_options.get("smart_pruning_factor", SMART_PRUNING_FACTOR) if search_options.get("smart_pruning", True) else 0.0
        self.smart_pruning_factor: float | None = None #None for the command line's
        self.first_move_bonus = clock_options.get("first_move_bonus", FIRST_MOVE_BONUS)
        self.book_ply_bonus = clock_options.get("book_ply_bonus", BOOK_PLY_BONUS)

    def names(self) -> list[str]:
        names = ["SyzygyPath", *SPIN_OPTIONS, "GPUs", *DECIMAL_OPTIONS, "SearchSettings"]
        return [name for name in names if self.gpu or name not in GPU_OPTIONS]

    #(CachePositions, RamLimitMb) on `gpus`: each as it was set, else fitted to the machine's memory (the tree's limit to a set cache
    #too), else the engine's defaults
    def memory(self, gpus: list[int] | None, cache_positions: int | None, ram_limit_mb: int | None) -> tuple[int, int]:
        fitted = fitted_memory(self.memory_mb, len(gpus) if gpus else 1, cache_positions) if self.memory_mb is not None else None
        fitted_cache, fitted_limit = fitted if fitted is not None else (CACHE_POSITIONS, 0)
        return fitted_cache if cache_positions is None else cache_positions, fitted_limit if ram_limit_mb is None else ram_limit_mb

    def lines(self) -> list[str]:
        cache_positions, ram_limit_mb = self.memory(self.command_line_gpus, None, None)
        defaults = {"SyzygyProbeLimit": MOST_PIECES, "MoveOverhead": round(MOVE_OVERHEAD_SECONDS * 1000), "CachePositions": cache_positions,
                    "RamLimitMb": ram_limit_mb, "AdvanceThreads": ADVANCE_THREADS, "GcThreads": GC_THREADS, "Leaves": self.leaves, "SmartPruningFactor": self.command_line_factor,
                    "FirstMoveBonus": self.first_move_bonus, "BookPlyBonus": self.book_ply_bonus,
                    "GPUs": ",".join(map(str, self.command_line_gpus)) if self.command_line_gpus else "<empty>"}
        lines = []
        for name in self.names():
            if name in SPIN_OPTIONS:
                lowest, highest = SPIN_OPTIONS[name]
                lines.append(f"option name {name} type spin default {defaults[name]} min {lowest} max {highest}")
            elif name in DECIMAL_OPTIONS:
                lines.append(f"option name {name} type string default {defaults[name]:g}")
            else:
                lines.append(f"option name {name} type string default {defaults.get(name, '<empty>')}")
        return lines

    #applies a setoption: what to tell the gui (an info string), None if nothing. A value the search could not take leaves the option as it was
    def set(self, name: str, value: str) -> str | None:
        names = self.names()
        name = next((known for known in names if known.lower() == name.lower()), name)
        if name not in names:
            return f"no option {name}"
        if name == "SyzygyPath":
            path = os.pathsep.join(filter(None, value.split(os.pathsep))) if value != "<empty>" else ""
            return self.set_tables(path or None, self.probe_limit)
        if name == "GPUs":
            return self.set_gpus(value)
        if name == "SearchSettings":
            try:
                self.settings = parse_changes("" if value == "<empty>" else value, engine_search_settings(self.tablebase or self.syzygy_path is not None))
            except (ValueError, OverflowError) as error: #a whole number setting of inf
                return f"{error}: the search's settings stay as they were"
            return None
        if name in DECIMAL_OPTIONS:
            return self.set_decimal(name, value)
        lowest, highest = SPIN_OPTIONS[name]
        try:
            number = int(value)
        except ValueError:
            number = None
        if number is None or not lowest <= number <= highest:
            return f"{name} is a whole number from {lowest} to {highest}, not {value!r}"
        if name == "SyzygyProbeLimit":
            return self.set_tables(self.syzygy_path, number)
        if name == "MoveOverhead":
            self.move_overhead_seconds = number / 1000
        elif name == "CachePositions":
            self.cache_positions = number
        elif name == "RamLimitMb":
            self.ram_limit_mb = number
        elif name == "GcThreads":
            self.gc_threads = number
        elif name == "Leaves":
            if number == 1 and self.gpus is not None and len(self.gpus) > 1:
                return "1 leaf a round is mcts.py's search, on one gpu: Leaves stays as it was"
            self.leaves = number
        else:
            self.advance_threads = number
        return None

    def set_gpus(self, value: str) -> str | None:
        if value == "<empty>":
            gpus = self.command_line_gpus
        else:
            try:
                gpus = parse_gpus(value)
            except ValueError as error:
                return f"{error}: GPUs stays as it was"
            if max(gpus) >= torch.cuda.device_count():
                return f"there is no cuda device {max(gpus)} ({torch.cuda.device_count()} found): GPUs stays as it was"
        if gpus is not None and len(gpus) > 1 and self.leaves == 1:
            return "several gpus need Leaves above 1: GPUs stays as it was"
        self.gpus = gpus
        return None

    def set_decimal(self, name: str, value: str) -> str | None:
        lowest, highest = DECIMAL_OPTIONS[name]
        try:
            number = float(value)
        except ValueError:
            number = None
        if number is None or not lowest <= number <= highest:
            return f"{name} is a number from {lowest:g} to {highest:g}, not {value!r}"
        if name == "SmartPruningFactor":
            self.smart_pruning_factor = number
        elif name == "FirstMoveBonus":
            self.first_move_bonus = number
        else:
            self.book_ply_bonus = number
        return None

    #the tables of `path` (None for the command line's) up to `limit` (None for the default). A SyzygyPath gives the most pieces it holds up to
    #the limit; the command line's take the limit or --tablebase-pieces. What to tell the gui, None if nothing
    def set_tables(self, path: str | None, limit: int | None) -> str | None:
        if path is None:
            pieces = self.default_pieces if limit is None else limit
        else:
            try:
                pieces = most_pieces(path, MOST_PIECES if limit is None else limit)
            except OSError as error:
                return f"{error}: the tables stay as they were"
            if not pieces:
                return f"{path} holds no tables: the tables stay as they were"
        problem = self.tables_problem(path, pieces)
        if problem is None:
            self.syzygy_path, self.tablebase_pieces, self.probe_limit = path, pieces, limit
        return problem

    #why the search could not open the tables of `path` (None for the command line's) up to `pieces`, None if it can
    def tables_problem(self, path: str | None, pieces: int) -> str | None:
        try:
            if path is not None:
                open_tablebase_path(path).close()
            elif self.tablebase:
                open_tablebase(pieces).close()
        except (OSError, ValueError) as error:
            return f"{error}: the tables stay as they were"
        return None

    #(whether the search uses tables, the search options)
    def search(self) -> tuple[bool, dict]:
        cache_positions, ram_limit_mb = self.memory(self.gpus, self.cache_positions, self.ram_limit_mb)
        options = {"tablebase_pieces": self.tablebase_pieces, "syzygy_path": self.syzygy_path, "cache_positions": cache_positions,
                   "memory_limit_mb": ram_limit_mb, "advance_threads": self.advance_threads, "gc_threads": self.gc_threads}
        if self.settings is not None:
            options["settings"] = {**self.command_line_settings, **self.settings}
        if self.smart_pruning_factor == 0:
            options["smart_pruning"] = False
        elif self.smart_pruning_factor is not None:
            options.update(smart_pruning=True, smart_pruning_factor=self.smart_pruning_factor)
        return self.tablebase or self.syzygy_path is not None, options

    def clock(self) -> dict:
        return {"first_move_bonus": self.first_move_bonus, "book_ply_bonus": self.book_ply_bonus, "move_overhead_seconds": self.move_overhead_seconds}


def main(checkpoint_path: Path, simulations: int = SIMULATIONS, gpu: bool = False, leaves: int = LEAVES,
         tablebase: bool = False, search_options: dict | None = None, precision: str = ENGINE_PRECISION, fp16_blocks: int = ENGINE_FP16_BLOCKS,
         clock_options: dict | None = None, infinite_until_stop: bool = False, gpus: list[int] | None = None, fit_memory: bool = False):
    torch.set_num_threads(1) #so that engines running side by side don't fight over cores
    search_options = search_options or {}
    clock_options = clock_options or {}
    options = Options(tablebase, search_options.get("tablebase_pieces", TABLEBASE_PIECES), gpu, gpus, leaves, search_options, clock_options,
                      machine_memory_mb() if fit_memory else None)
    player = None
    networks = None #a load's, kept while the search is built again for other options
    loaded_for = built_with = None #the options the networks were loaded for, and those the player was built with
    given_up = 0 #the searches given up as stuck (SearchGivenUp)
    board = chess.Board()
    clock = Clock(**options.clock())
    commands = Commands(sys.stdin, infinite_until_stop)
    #the move that answers if the search under way fails: its newest info line's, until then the one the last search planned for this position
    newest: list[chess.Move] = []
    planned: dict[str, chess.Move] = {} #the position the last search expected after its move and the reply (its epd), and its move there

    #the player for the options as they stand. One set after the load builds the search again, with a new tree and cache (fastchess sends
    #its options after the first isready): on the networks already loaded unless it is Leaves or GPUs, which they are loaded for
    def ready() -> EngineSearch:
        nonlocal player, networks, loaded_for, built_with
        if options.gpus is not None and not options.gpus:
            raise RuntimeError("--gpus all found no cuda device")
        load_options, build_options = (options.leaves, options.gpus), options.search()
        if player is not None and (loaded_for, built_with) == (load_options, build_options):
            return player
        #the old search's tree and cache are freed before the new one's are made, and so the old networks
        player = None
        if networks is None or loaded_for != load_options:
            networks = None
            networks = load_networks(checkpoint_path, gpu, options.leaves, precision, fp16_blocks, options.gpus)
            loaded_for = load_options
        use_tablebase, set_options = build_options
        player = build_player(networks, use_tablebase, {**search_options, **set_options, **after_given_up(set_options, given_up)})
        built_with = build_options
        return player

    #go's move, None in a game that is over. A go until stop returns once told to stop, also when its search ended by itself, as UCI asks
    def move_for(go: Go) -> chess.Move | None:
        newest.clear()
        if not any(board.legal_moves):
            send("info string the game is over, there is no move to play")
            return None
        plan = planned.get(board.epd())
        if plan is not None and plan in board.legal_moves:
            newest.append(plan)
        searching = ready()
        for number in go_numbers(go.arguments)[1]:
            send(f"info string go's {number} is not a whole number: left out")
        nodes, seconds = clock.limits(go.arguments, board, simulations)
        if seconds is not None:
            #what the go has taken already (as a player built again after a failed search) is the move's own time
            seconds = max(0.0, seconds - (time.perf_counter() - go.received))
        if go.until_stop:
            nodes = seconds = None

        def running(report: SearchReport) -> None:
            newest[:] = report.line[:1]
            send(info_line(report, time.perf_counter() - go.received))
        report = searching.search(board, nodes, seconds, clock.extension, go.stop, running)
        clock.searched(time.perf_counter() - go.received, score_to_centipawns(report.score))
        move = report.line[0]
        planned.clear()
        if len(report.line) >= 3:
            expected = board.copy(stack=False)
            expected.push(move)
            expected.push(report.line[1])
            planned[expected.epd()] = report.line[2]
        send(info_line(report, time.perf_counter() - go.received))
        if go.until_stop:
            go.stop.wait()
        return move

    #a search that fails still answers, with its newest info line's move, else the last search's planned one, else the first legal move; the gui is
    #told, stderr has the traceback. The next go builds the player again, as its tree may be left half done, on the networks the failed search
    #left fit to search (networks_left); only those it could not are loaded again
    def fallback_move(error: BaseException) -> chess.Move:
        nonlocal networks, given_up
        traceback.print_exception(error)
        if isinstance(error, SearchGivenUp):
            given_up += 1
        move = newest[0] if newest else next(iter(board.legal_moves))
        send(f"info string the search failed ({error!r}): playing {move.uci()}")
        networks = networks_left(networks, player, error)
        return move

    while (received := commands.next()) is not None:
        command, arguments, go = received

        if command == "uci":
            send(f"id name {ENGINE_NAME} {engine_version()}")
            send("id author William Gong")
            for line in options.lines():
                send(line)
            send("uciok")

        elif command == "isready":
            #loaded here, not at startup, so "uci" is answered at once
            ready()
            send("readyok")

        elif command == "setoption":
            told = options.set(*option_name_and_value(arguments))
            for name, value in options.clock().items():
                setattr(clock, name, value)
            if told is not None:
                send(f"info string {told}")

        elif command == "ucinewgame":
            board = chess.Board()
            clock = Clock(**options.clock())
            if isinstance(player, EngineSearch):
                player.new_game()

        elif command == "position":
            try:
                board = parse_position(arguments)
            except ValueError as error:
                send(f"info string {error}: the last position stays")

        elif command == "go":
            failed = False
            try:
                move = move_for(go)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as error: #pyo3's PanicException, a rust panic, is not an Exception
                move, failed = fallback_move(error), True
            send(f"bestmove {move.uci() if move is not None else '0000'}")
            if failed:
                #the failed search's tree is freed once its move is out, as a big one takes a while
                player = None
            elif move is not None:
                advance_after(player, board, move)
            commands.finished(go)

        elif command == "quit":
            break

        #anything else (debug, register, ...) is ignored, as UCI allows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="the model as a UCI engine")
    parser.add_argument("checkpoint", nargs="?", help="a model.pt; default the run that finished last")
    parser.add_argument("--simulations", type=int, default=SIMULATIONS,
                        help="the simulations of a go without movetime, nodes or wtime/btime, default %(default)s")
    parser.add_argument("--gpu", action="store_true", help="run the model on the gpu")
    parser.add_argument("--leaves", type=int, default=LEAVES,
                        help="with --gpu: leaves gathered for each network call, default %(default)s; 1 is mcts.py's search")
    parser.add_argument("--precision", choices=PRECISIONS,
                        help=f"with --gpu: the network's precision (engine_search.PRECISIONS), default {ENGINE_PRECISION}")
    parser.add_argument("--gpus", type=gpus_argument,
                        help="with --gpu: the cuda devices to search on at once, e.g. 0,1,2,3 or all, a thread driving each; "
                             "default the current one. On more than one, for --leaves above 1, the search is another (more leaves out): the "
                             "threads descend in the one tree at once, each pinned to a cpu by the topology and asleep while its gpu works")
    parser.add_argument("--fp16-blocks", type=int,
                        help=f"for the int8 network: the blocks kept in fp16 besides the last, those whose int8 costs the policy most "
                             f"(engine/quantization.py), default {ENGINE_FP16_BLOCKS}; 0 for every other block in int8")
    parser.add_argument("--tablebase", action="store_true", help="positions of at most --tablebase-pieces pieces from the syzygy tables")
    parser.add_argument("--tablebase-pieces", type=int, choices=[table_set.pieces for table_set in TABLE_SETS], default=TABLEBASE_PIECES,
                        help="for --tablebase: the most pieces, default %(default)s; 6 needs python -m engine.tablebase --pieces 6, and without "
                             "the 6 piece dtz tables searches those positions rather than playing the tables' move")
    parser.add_argument("--no-smart-pruning", dest="smart_pruning", action="store_false",
                        help="with --gpu: search all of go's movetime or nodes even once the move is decided (lc0's SmartPruningFactor=0)")
    parser.add_argument("--smart-pruning-factor", type=float, default=SMART_PRUNING_FACTOR,
                        help="with --gpu: smart pruning stops once the most visited move leads by more than the simulations left / "
                             "this, default %(default)s; lc0's 1.33 bets that the second move cannot get all of them")
    parser.add_argument("--first-move-bonus", type=float, default=FIRST_MOVE_BONUS,
                        help="on a clock: the game's first search gets this + --book-ply-bonus x its ply (at most "
                             f"{MOST_BOOK_PLIES}) shares more than the searches after it, default %(default)s; lc0's 1.8")
    parser.add_argument("--book-ply-bonus", type=float, default=BOOK_PLY_BONUS, help="for --first-move-bonus, default %(default)s; lc0's 0.25")
    parser.add_argument("--search-settings", default="", help="changes to the search's settings (engine_search.py), e.g. c_puct=0.6")
    parser.add_argument("--infinite-until-stop", action="store_true",
                        help="go infinite searches until stop, as UCI and analysis guis ask; without it it runs --simulations, which "
                             "cutechess-cli's tc=inf games need")
    parser.add_argument("--fit-memory", action="store_true",
                        help="CachePositions and RamLimitMb default to what fits the machine's memory (fitted_memory): the engine takes "
                             "two fifths of it, as on a tournament's machine, which the other engine shares")
    arguments = parser.parse_args()
    if arguments.tablebase_pieces != TABLEBASE_PIECES and not arguments.tablebase:
        parser.error("--tablebase-pieces needs --tablebase")
    if arguments.precision is not None and not arguments.gpu:
        parser.error("--precision needs --gpu")
    if arguments.smart_pruning_factor <= 0:
        parser.error("--smart-pruning-factor is positive; --no-smart-pruning for none")
    if arguments.gpus is not None and not (arguments.gpu and (len(arguments.gpus) == 1 or arguments.leaves > 1)):
        parser.error("--gpus needs --gpu, and on more than one gpu --leaves above 1")
    if arguments.fp16_blocks is not None and not (arguments.gpu and arguments.precision in (None, "int8")):
        parser.error("--fp16-blocks needs --gpu and the int8 network")
    if arguments.fp16_blocks is not None and arguments.fp16_blocks < 0:
        parser.error("--fp16-blocks is 0 or more")
    main(Path(arguments.checkpoint) if arguments.checkpoint else latest_checkpoint(),
         simulations=arguments.simulations, gpu=arguments.gpu, leaves=arguments.leaves, tablebase=arguments.tablebase,
         precision=arguments.precision or ENGINE_PRECISION, infinite_until_stop=arguments.infinite_until_stop, gpus=arguments.gpus,
         fit_memory=arguments.fit_memory,
         fp16_blocks=ENGINE_FP16_BLOCKS if arguments.fp16_blocks is None else arguments.fp16_blocks,
         search_options={"smart_pruning": arguments.smart_pruning, "tablebase_pieces": arguments.tablebase_pieces,
                         "settings": parse_changes(arguments.search_settings, engine_search_settings(arguments.tablebase)),
                         "smart_pruning_factor": arguments.smart_pruning_factor},
         clock_options={"first_move_bonus": arguments.first_move_bonus, "book_ply_bonus": arguments.book_ply_bonus})
