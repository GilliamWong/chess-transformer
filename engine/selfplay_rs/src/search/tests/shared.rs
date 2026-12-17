use super::*;
use crate::search::shared::{SharedCache, SharedTree, Together};
use std::cell::Cell;
use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64};
use std::time::{Duration, Instant};

mod held;

const KING_AND_QUEEN: &str = "8/8/8/4k3/8/8/8/4K2Q w - - 0 1";
const KINGS_AND_A_BLOCKED_PAWN: &str = "4k3/8/8/3p4/3P4/8/8/4K3 w - - 0 1";
const KING_AND_ROOK: &str = "8/8/8/4k3/8/8/8/4K2R w - - 0 1";
const CORNERED_KING: &str = "7k/8/5K2/8/8/8/8/6Q1 w - - 0 1";
const POSITIONS: [(&str, &[&str]); 5] = [(START, OPENING), (ROOKS, &[]), (LOCKED_PAWNS, &[]), (MATE_IN_TWO, &[]), (KING_AND_ROOK, &[])];

struct SharedNetwork {
    move_ids: MoveIds,
    cache: SharedCache,
}

impl SharedNetwork {
    fn new() -> SharedNetwork {
        SharedNetwork {
            move_ids: MoveIds::new((0..MOVE_ID_TABLE_LENGTH).map(|index| (index % MOVE_IDS) as i16).collect()),
            cache: SharedCache::new(1 << 20),
        }
    }
}

fn shared_tree_after(fen: &str, moves: &[&str]) -> SharedTree {
    let tree = tree_after(fen, moves);
    SharedTree::new(tree.board, tree.keys).with_solid_links(8, 2)
}

fn seed_of(board: &[u8]) -> u64 {
    board.iter().fold(0, |hash, &token| mix(hash ^ u64::from(token)))
}

fn finish_round(tree: &SharedTree, round: u64, boards: &[u8], settings: &SearchSettings, network: &SharedNetwork) {
    let _hold = tree.hold();
    let leaves = tree.take_round(round);
    let boards = boards.as_chunks::<TOKENS_PER_BOARD>().0;
    assert_eq!(leaves.len(), boards.len());
    let mut logits = Vec::new();
    for (index, (leaf, board)) in leaves.into_iter().zip(boards).enumerate() {
        let seed = seed_of(board);
        let answer = |column| answer(board, seed, column);
        //every other leaf is finished from its logits in move order, as the engine's lean rows give them
        if index % 2 == 0 {
            tree.finish_leaf(leaf, answer, ANSWER_WIDTH, &network.move_ids, Some(&network.cache), settings, &mut logits);
        } else {
            logits.clear();
            logits.extend(leaf.moves.iter().map(|&chess_move| answer(network.move_ids.id(chess_move, leaf.turn))));
            tree.finish_leaf_in_order(leaf, &mut logits, answer(ANSWER_WIDTH_LAST), Some(&network.cache), settings);
        }
    }
}

//search_in_flight's rounds on this thread, each gathered with `helpers` threads beside it (gather_helped); returns every round's boards
fn run_rounds(
    tree: &SharedTree,
    next_round: &AtomicU64,
    simulations: u32,
    in_flight: usize,
    most_leaves: u32,
    settings: &SearchSettings,
    tables: Option<&Tables>,
    network: &SharedNetwork,
    memory_limit: usize,
    helpers: usize,
) -> Vec<Vec<u8>> {
    let (mut rounds, mut gathered) = (VecDeque::new(), Vec::new());
    loop {
        let room = tree.root().visits() as usize + tree.pending() < simulations as usize && !tree.is_full();
        if room && rounds.len() < in_flight {
            let leaves = (tree.root().visits() / 16).clamp(1, most_leaves);
            let id = next_round.fetch_add(1, Ordering::Relaxed);
            let round = Round { id, leaves, simulations: 3 * leaves, collisions: leaves, visit_limit: simulations, memory_limit };
            let mut boards = Vec::new();
            let queued = if helpers == 0 {
                tree.gather(&round, settings, tables, Some(&network.cache), &mut boards)
            } else {
                gather_helped(tree, &round, helpers, settings, tables, &network.cache, &mut boards)
            };
            assert_eq!(boards.len(), queued.len() * TOKENS_PER_BOARD);
            tree.queue(id, queued);
            gathered.push(boards.clone());
            rounds.push_back((id, boards));
            continue;
        }
        let Some((id, boards)) = rounds.pop_front() else { break };
        finish_round(tree, id, &boards, settings, network);
    }
    gathered
}

//a round's gather as Searches gathers it with helpers: the call asks for them once it has made `alone` simulations (none or a third of
//the round's, by turns), and they then gather beside it until it ends; their leaves and boards follow its own
fn gather_helped(
    tree: &SharedTree,
    round: &Round,
    helpers: usize,
    settings: &SearchSettings,
    tables: Option<&Tables>,
    cache: &SharedCache,
    boards: &mut Vec<u8>,
) -> Vec<PendingLeaf> {
    let together = Together::default();
    let (called, ended) = (AtomicBool::new(false), AtomicBool::new(false));
    let alone = if round.id % 2 == 0 { 0 } else { round.simulations / 3 };
    std::thread::scope(|scope| {
        let helping: Vec<_> = (0..helpers)
            .map(|_| {
                scope.spawn(|| {
                    let mut boards = Vec::new();
                    while !called.load(Ordering::Acquire) {
                        if ended.load(Ordering::Acquire) {
                            return (Vec::new(), boards);
                        }
                        std::thread::yield_now();
                    }
                    (tree.gather_together(round, &together, None, settings, tables, Some(cache), &mut boards), boards)
                })
            })
            .collect();
        let call_for_help = || called.store(true, Ordering::Release);
        let mut queued = tree.gather_together(round, &together, Some((alone, &call_for_help)), settings, tables, Some(cache), boards);
        ended.store(true, Ordering::Release);
        for helper in helping {
            let (leaves, helper_boards) = helper.join().expect("a helper");
            queued.extend(leaves);
            boards.extend(helper_boards);
        }
        queued
    })
}

fn shared_in_flight(
    tree: &SharedTree,
    simulations: u32,
    in_flight: usize,
    settings: &SearchSettings,
    tables: Option<&Tables>,
    network: &SharedNetwork,
    memory_limit: usize,
) -> Vec<Vec<u8>> {
    run_rounds(tree, &AtomicU64::new(0), simulations, in_flight, 64, settings, tables, network, memory_limit, 0)
}

fn search_on_threads(
    tree: &SharedTree,
    threads: usize,
    simulations: u32,
    in_flight: usize,
    most_leaves: u32,
    settings: &SearchSettings,
    network: &SharedNetwork,
    memory_limit: usize,
) {
    helped_search_on_threads(tree, threads, 0, simulations, in_flight, most_leaves, settings, network, memory_limit);
}

//search_on_threads with `helpers` threads beside each of the threads' gathers
fn helped_search_on_threads(
    tree: &SharedTree,
    threads: usize,
    helpers: usize,
    simulations: u32,
    in_flight: usize,
    most_leaves: u32,
    settings: &SearchSettings,
    network: &SharedNetwork,
    memory_limit: usize,
) {
    crate::search::shared::JITTER.store(true, Ordering::Relaxed);
    let next_round = AtomicU64::new(0);
    std::thread::scope(|scope| {
        for _ in 0..threads {
            scope.spawn(|| run_rounds(tree, &next_round, simulations, in_flight, most_leaves, settings, None, network, memory_limit, helpers));
        }
    });
}

fn gather_with<'a>(
    settings: &'a SearchSettings,
    tables: Option<&'a Tables>,
) -> impl FnMut(&mut Tree, &Round, &Cache, &mut Vec<u8>) -> u32 + 'a {
    move |tree, round, cache, boards| tree.gather(round, settings, tables, Some(cache), boards)
}

fn proven_nodes(tree: &Tree) -> usize {
    tree.nodes.iter().filter(|node| node.proof.is_some()).count()
}

//the same, in a shared tree: no leaf stays waiting for the probe that failed, and the numbers are the search without tables'
#[test]
fn a_shared_search_with_tables_that_fail_is_the_search_without_tables() {
    let (tables, settings) = (failing_tables(), settings(true));
    for in_flight in [1, 3] {
        let (with, without) = (shared_tree_after(QUEEN_AND_PAWN, &[]), shared_tree_after(QUEEN_AND_PAWN, &[]));
        let rounds_with = shared_in_flight(&with, 3_000, in_flight, &settings, Some(&tables), &SharedNetwork::new(), usize::MAX);
        let rounds_without = shared_in_flight(&without, 3_000, in_flight, &settings, None, &SharedNetwork::new(), usize::MAX);
        assert_eq!(rounds_with, rounds_without);
        assert_eq!((with.pending(), with.root().visits()), (0, without.root().visits()));
        assert_eq!(with.principal_variation(), without.principal_variation());
    }
    assert!(tables.failures() > 0, "no probe failed");
    let (mut with, mut without) = (shared_tree_after(QUEEN_AND_PAWN, &[]), shared_tree_after(QUEEN_AND_PAWN, &[]));
    shared_in_flight(&with, 1_000, 1, &settings, Some(&tables), &SharedNetwork::new(), usize::MAX);
    shared_in_flight(&without, 1_000, 1, &settings, None, &SharedNetwork::new(), usize::MAX);
    let line = [best_edge(&with).expect("a move")];
    for (tree, tables) in [(&mut with, Some(&tables)), (&mut without, None)] {
        tree.move_root(&line);
        tree.drop_stale_leaves(&settings, tables);
        tree.drain();
    }
    assert_eq!(with.root().visits(), without.root().visits());
    assert_eq!(with.allocated_bytes(), without.allocated_bytes());
}

//a reader of the moves' nodes needs no gate: a node made solid beside it must not turn a list it has found into a slot's number
#[test]
fn a_list_made_solid_between_a_readers_loads_is_read_as_it_was() {
    let (settings, network) = (settings(false), SharedNetwork::new());
    let tree = SharedTree::new(tree_after(START, OPENING).board, tree_after(START, OPENING).keys).with_solid_links(1_000, 2);
    shared_in_flight(&tree, 600, 2, &settings, None, &network, usize::MAX);
    let root = tree.root();
    let found: Vec<_> = root.edges().map(|edge| (tree.child_index(root, edge), tree.visits(root, edge))).collect();
    assert!(found.iter().filter(|(child, _)| child.is_some()).count() > 5);
    assert_eq!(tree.lists_and_solids().1, 0);

    crate::search::shared::AFTER_CHILDREN_LOADED.set(Some(|tree, node| tree.solidify(node)));
    let read: Vec<_> = root.edges().map(|edge| (tree.child_index(root, edge), tree.visits(root, edge))).collect();
    crate::search::shared::AFTER_CHILDREN_LOADED.set(None);
    assert_eq!(read, found);
    assert!(tree.lists_and_solids().1 > 0, "no list was made solid");
}

//under a memory limit the room a move freed is left alone while the arenas are below it, so that what the next search makes lies together
//at their ends; without a limit, or once the arenas have grown to it, it is given out at once
#[test]
fn the_room_a_move_freed_is_given_out_without_a_memory_limit_or_once_the_arenas_have_grown_to_it() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let searched = shared_tree_after(START, OPENING);
    shared_in_flight(&searched, 3_000, 2, &settings, None, &network, usize::MAX);
    //a move whose tree is a part of the whole
    let root = searched.root();
    let edge = root
        .edges()
        .filter(|&edge| searched.child(root, edge).is_some_and(|child| child.has_edges() && child.visits() >= 20))
        .min_by_key(|&edge| searched.visits(root, edge))
        .expect("a move");
    //the arenas' growth and the bytes in use's, in a search that goes on after the move
    let growth = |memory_limit: fn(&SharedTree) -> usize| {
        let mut tree = SharedTree::from_tree(&searched.to_tree());
        tree.move_root(&[edge]);
        tree.drain();
        let (arenas, in_use) = (tree.footprint_bytes(), tree.allocated_bytes());
        let visits = tree.root().visits() + 1_500;
        shared_in_flight(&tree, visits, 2, &settings, None, &network, memory_limit(&tree));
        (tree.footprint_bytes() - arenas, tree.allocated_bytes() - in_use)
    };
    let (arenas, in_use) = growth(|_| 1 << 30);
    assert!(in_use > 100_000 && arenas * 10 >= in_use * 9, "{arenas} bytes of arenas for {in_use} bytes made, below a limit");
    let (arenas, in_use) = growth(|_| usize::MAX);
    assert!(arenas * 2 < in_use, "{arenas} bytes of arenas for {in_use} bytes made, without a limit");
    //a limit the arenas are at already
    let (arenas, in_use) = growth(|tree| tree.footprint_bytes());
    assert!(arenas * 2 < in_use, "{arenas} bytes of arenas for {in_use} bytes made, at a limit");
}

//freed room is held back only under a limit the arenas are below, with room left in the node table
#[test]
fn freed_room_is_held_back_only_below_a_limit_with_nodes_to_spare() {
    use crate::search::shared::holds_back_freed_room;
    assert!(holds_back_freed_room(1 << 30, 1 << 20, 0));
    assert!(!holds_back_freed_room(usize::MAX, 1 << 20, 0));
    assert!(!holds_back_freed_room(1 << 30, 1 << 30, 0));
    assert!(!holds_back_freed_room(1 << 30, 1 << 20, usize::MAX));
}

//a descent over the memory limit gives up when no garbage is left and no thread is freeing any, and the room is looked at then: the
//thread that held the last batch may have freed it since the descent last looked
#[test]
fn a_descent_gets_the_room_that_the_last_batch_frees() {
    let (settings, network) = (settings(false), SharedNetwork::new());
    let searched = shared_tree_after(START, OPENING);
    shared_in_flight(&searched, 2_000, 2, &settings, None, &network, usize::MAX);
    let edge = best_edge(&searched).expect("a move");
    let moved = || {
        let mut tree = SharedTree::from_tree(&searched.to_tree());
        tree.move_root(&[edge]);
        tree
    };
    let drained = moved();
    assert!(drained.has_garbage());
    drained.drain();
    let limit = drained.allocated_bytes() + crate::search::shared::DESCENT_BYTES;
    let mut refused = 0;
    for _ in 0..300 {
        let tree = Arc::new(moved());
        tree.start_sweepers(2);
        refused += usize::from(!tree.reserve(limit, true));
        tree.quiet(|| tree.close());
        tree.join_sweepers();
    }
    assert_eq!(refused, 0, "{refused} descents of 300 were refused room that the garbage frees");
}

//the same, in a shared tree: and the leaf stops waiting and gives back its reservation, as any leaf does
#[test]
fn a_shared_answer_that_is_no_number_leaves_equal_priors_or_a_draw_and_is_not_cached() {
    let settings = SearchSettings { value_sharpness: 1.0, ..settings(false) };
    for (logit, value, equal, backed_up) in NOT_NUMBERS {
        let (tree, network) = (shared_tree_after(START, &[]), SharedNetwork::new());
        let round = Round { id: 0, leaves: 1, simulations: 1, collisions: 0, visit_limit: 100, memory_limit: 1 << 30 };
        let queued = tree.gather(&round, &settings, None, Some(&network.cache), &mut Vec::new());
        let (key, check, first_move) = (queued[0].key, queued[0].check, network.move_ids.id(queued[0].moves[0], queued[0].turn));
        tree.queue(0, queued);
        let answer = |column: usize| match column {
            ANSWER_WIDTH_LAST => value,
            _ if column == first_move => logit,
            _ => 0.01 * column as f32,
        };
        {
            let _hold = tree.hold();
            for leaf in tree.take_round(0) {
                tree.finish_leaf(leaf, answer, ANSWER_WIDTH, &network.move_ids, Some(&network.cache), &settings, &mut Vec::new());
            }
        }
        let root = tree.root();
        let equal_priors =
            root.edges().enumerate().all(|(rank, edge)| tree.prior(root, edge) == f64::from(equal_prior(rank, root.edges().len())));
        assert_eq!((root.visits(), tree.pending(), tree.reserved_bytes(), equal_priors), (1, 0, 0, equal), "{logit} {value}");
        assert!(root.edges().all(|edge| tree.prior(root, edge).is_finite()), "{logit} {value}");
        assert_eq!(root.value_sum(), f64::from(1.0 - backed_up), "{logit} {value}");
        assert!(network.cache.get(key, check, &mut Vec::new()).is_none(), "{logit} {value}: the answer is cached");
    }
}

#[test]
fn one_thread_searches_as_tree_does() {
    let tables = tables();
    let mut proven = 0;
    for (fen, moves, simulations, certainty, tables) in cases(&tables) {
        let settings = settings(certainty);
        for in_flight in [1, 2, 3] {
            let mut old = tree_after(fen, moves);
            let old_rounds =
                search_in_flight(&mut old, simulations, in_flight, &settings, &mut Network::new(), gather_with(&settings, tables));
            let new = shared_tree_after(fen, moves);
            let new_rounds = shared_in_flight(&new, simulations, in_flight, &settings, tables, &SharedNetwork::new(), usize::MAX);
            assert!(old_rounds == new_rounds, "{fen}, {in_flight} in flight: the rounds' boards");
            assert_eq!(new.counts.orphans.load(Ordering::Relaxed), 0);
            let new = new.to_tree();
            assert_same_trees(&old, &new);
            proven += proven_nodes(&new);
        }
    }
    assert!(proven > 0, "{proven} proven nodes");
}

fn check_tree(tree: &SharedTree, settings: &SearchSettings) {
    tree.assert_waiting_counts();
    walk(tree, tree.root_index(), &tree.board, &mut tree.keys.clone(), settings, false);
}

//a tree whose root moved: a leaf taken out as stale has no visit until it is searched again
fn check_reused_tree(tree: &SharedTree, settings: &SearchSettings) {
    tree.assert_waiting_counts();
    walk(tree, tree.root_index(), &tree.board, &mut tree.keys.clone(), settings, true);
}

fn walk(tree: &SharedTree, id: usize, board: &Chess, keys: &mut Vec<u64>, settings: &SearchSettings, reused: bool) {
    let node = tree.node(id);
    let (visits, in_flight) = node.counts();
    assert_eq!(in_flight, 0, "a node with simulations in flight after the search");
    assert!(visits > 0 || reused, "a node of the tree without a visit");
    if visits == 0 {
        assert!(node.edges().is_empty(), "a node without a visit has moves");
        return;
    }
    let edges = node.edges();
    let has_visits = |child: &usize| !reused || tree.node(*child).visits() > 0;
    let children: Vec<(usize, usize)> =
        edges.clone().filter_map(|edge| tree.child_index(node, edge).map(|child| (edge, child))).filter(|(_, child)| has_visits(child)).collect();
    if edges.is_empty() {
        //a game's end or a repeat, reached again and again: every visit scored its result
        let legal_moves = board.legal_moves();
        let over = if id == tree.root_index() { None } else { game_result(board, keys, &legal_moves, settings.draw, None) };
        let (&leaf_key, path_keys) = keys[tree.keys.len() - 1..].split_last().expect("the root's key");
        let value = over.or_else(|| path_keys.contains(&leaf_key).then_some(settings.draw));
        match (node.proof(), value) {
            (Some(proof), Some(_)) => assert_close(node.value_sum(), f64::from(visits) * proof.value, visits, "a proven leaf's sum"),
            (None, Some(value)) => assert_close(node.value_sum(), f64::from(visits) * (1.0 - value), visits, "a leaf's sum"),
            (_, None) => panic!("a leaf the network never expanded and the rules do not end"),
        }
        return;
    }
    let (picked, best) = tree.picked_and_best(id, settings);
    assert_eq!(picked, best, "the pick of node {id}");
    let mut tokens = Vec::new();
    encode_board(board, &mut tokens);
    let own = 1.0 - f64::from(sharpen(answer(&tokens, seed_of(&tokens), ANSWER_WIDTH - 1), settings.value_sharpness));
    let moves: u32 = children.iter().map(|&(_, child)| tree.node(child).visits()).sum();
    let below: f64 = children.iter().map(|&(_, child)| f64::from(tree.node(child).visits()) - tree.node(child).value_sum()).sum();
    match node.proof() {
        None => {
            assert_eq!(visits, 1 + moves, "visits of an unproven node");
            assert_close(node.value_sum(), own + below, visits, "an unproven node's sum");
        }
        Some(proof) => assert_close(node.value_sum(), f64::from(visits) * proof.value, visits, "a proven node's sum"),
    }
    let visited = python_sum(children.iter().map(|&(edge, _)| tree.prior(node, edge))).sqrt();
    assert_eq!(node.visited_policy_sqrt().to_bits(), visited.to_bits(), "visited policy");
    //off by the stored priors' rounding, the tail's 8 bits most
    let priors: f64 = edges.clone().map(|edge| tree.prior(node, edge)).sum();
    assert!((priors - 1.0).abs() < 2e-2, "priors add up to {priors}");
    if let Some(proof) = node.proof().filter(|_| id != tree.root_index()) {
        let mut best = None::<Proof>;
        let mut all_proven = true;
        for edge in edges.clone() {
            match tree.child(node, edge).and_then(|child| child.proof()) {
                Some(found) if best.is_none_or(|best| proof_rank(&found) > proof_rank(&best)) => best = Some(found),
                Some(_) => {}
                None => all_proven = false,
            }
        }
        let best = best.expect("a proven node with a proven move");
        assert!(best.outcome == Outcome::Win || all_proven, "a proof without its moves' proofs");
        let outcome = match best.outcome {
            Outcome::Win => Outcome::Loss,
            Outcome::Draw => Outcome::Draw,
            Outcome::Loss => Outcome::Win,
        };
        assert_eq!(proof.outcome, outcome);
    }
    for (edge, child) in children {
        let mut next = board.clone();
        next.play_unchecked(tree.chess_move(edge).to_move(&next));
        keys.push(tree.node(child).key());
        walk(tree, child, &next, keys, settings, reused);
        keys.pop();
    }
}

fn assert_close(found: f64, expected: f64, visits: u32, what: &str) {
    assert!((found - expected).abs() <= 1e-9 * f64::from(visits.max(1)), "{what}: {found} against {expected} over {visits} visits");
}

//`base`'s settings with and without certainty
fn search_each_position_on_threads(base: SearchSettings, mut check: impl FnMut(&SharedTree, &SearchSettings)) {
    for (fen, moves) in POSITIONS {
        for certainty in [false, true] {
            let settings = SearchSettings { certainty, ..base };
            for threads in [2, 4, 8, 24] {
                for in_flight in [1, 3] {
                    let tree = shared_tree_for(fen, moves, &settings);
                    search_on_threads(&tree, threads, 3_000, in_flight, 16, &settings, &SharedNetwork::new(), usize::MAX);
                    assert_eq!(tree.pending(), 0);
                    let visits = tree.root().visits();
                    assert!((3_000..3_000 + 64 * threads as u32).contains(&visits), "{visits}");
                    check(&tree, &settings);
                }
            }
        }
    }
}

#[test]
fn searches_on_many_threads_leave_a_consistent_tree() {
    search_each_position_on_threads(settings(false), |tree, settings| {
        check_tree(tree, settings);
        let (lists, solids) = tree.lists_and_solids();
        assert!(lists > 0 && solids > 0, "{lists} lists, {solids} solid");
    });
}

#[test]
fn proofs_on_many_threads_leave_consistent_sums() {
    let settings = settings(true);
    let mut exclusive = 0;
    for fen in [KING_AND_QUEEN, KING_AND_ROOK, MATE_IN_TWO, CORNERED_KING] {
        for repeat in 0..12 {
            let tree = shared_tree_after(fen, &[]);
            search_on_threads(
                &tree,
                [2, 3, 5, 8, 16, 32][repeat % 6],
                4_000,
                1 + repeat % 3,
                16,
                &settings,
                &SharedNetwork::new(),
                usize::MAX,
            );
            check_tree(&tree, &settings);
            exclusive += tree.counts.exclusive.load(Ordering::Relaxed);
        }
    }
    assert!(exclusive > 100, "{exclusive} exclusive sections");
}

#[test]
fn a_search_ends_at_its_memory_limit_as_the_same_search() {
    let memory_limit = 4_000_000;
    let settings = settings(true);
    let limited = shared_tree_after(START, &[]);
    shared_in_flight(&limited, 1_000_000, 2, &settings, None, &SharedNetwork::new(), memory_limit);
    let reached = limited.root().visits();
    assert!(
        limited.is_full() && reached < 1_000_000 && limited.allocated_bytes() <= memory_limit,
        "{reached} {}",
        limited.allocated_bytes()
    );

    let unlimited = shared_tree_after(START, &[]);
    shared_in_flight(&unlimited, reached, 2, &settings, None, &SharedNetwork::new(), usize::MAX);
    assert!(!unlimited.is_full() && limited.allocated_bytes() > memory_limit / 2);
    assert_same_trees(&unlimited.to_tree(), &limited.to_tree());

    for threads in [2, 8] {
        let crowded = shared_tree_after(START, &[]);
        search_on_threads(&crowded, threads, 1_000_000, 2, 64, &settings, &SharedNetwork::new(), memory_limit);
        assert!(crowded.is_full() && crowded.pending() == 0 && crowded.allocated_bytes() <= memory_limit);
        check_tree(&crowded, &settings);
    }
}

#[test]
fn a_search_under_a_memory_limit_gives_back_every_reservation() {
    let settings = settings(true);
    let tree = shared_tree_after(START, &[]);
    shared_in_flight(&tree, 3_000, 2, &settings, None, &SharedNetwork::new(), 4_000_000);
    assert!(!tree.is_full());
    assert_eq!(tree.reserved_bytes(), 0, "one thread");
    for threads in [2, 8] {
        let crowded = shared_tree_after(START, &[]);
        search_on_threads(&crowded, threads, 3_000, 2, 16, &settings, &SharedNetwork::new(), 4_000_000);
        assert_eq!(crowded.reserved_bytes(), 0, "{threads} threads");
    }
}

//a graph's move's word is among the bytes a tree counts, 8 more a link: a search ends within its memory limit, on one
//thread and on many, and its sums are whole
#[test]
fn a_graphs_search_ends_within_its_memory_limit() {
    let (memory_limit, settings) = (4_000_000, graph_settings(true));
    for threads in [1, 8] {
        let tree = graph_shared_tree_after(START, &[]);
        search_on_threads(&tree, threads, 1_000_000, 2, 64, &settings, &SharedNetwork::new(), memory_limit);
        assert!(tree.is_full() && tree.pending() == 0 && tree.allocated_bytes() <= memory_limit, "{} bytes", tree.allocated_bytes());
        assert_eq!(tree.reserved_bytes(), 0, "{threads} threads");
        //link 0 is none's
        let (_, link_bytes) = tree.arena_bytes()[2];
        assert_eq!(link_bytes, (tree.in_use().links + 1) * 24, "a link's bytes and its word's");
        check_after_search(&tree, &settings, false);
    }
}

//positions that share a 64-bit key (TCEC game 54's "the moved piece", ~1% of long games): a move to one never takes the other's
//node, whether a descent makes the move's node or a known pass links it, and every move leads to its own position
#[test]
fn a_position_whose_key_another_holds_gets_a_node_of_its_own() {
    let settings = graph_settings(false);
    for threads in [1, 4] {
        let tree = graph_shared_tree_after(START, &[]);
        search_on_threads(&tree, threads, 60, 1, 4, &settings, &SharedNetwork::new(), usize::MAX);
        let root = tree.root();
        let taken = root.edges().find_map(|edge| tree.child_index(root, edge)).expect("a move with a node");
        let mut clashing = Vec::new();
        for edge in root.edges().filter(|&edge| tree.child_index(root, edge).is_none()) {
            let mut board = tree.board.clone();
            board.play_unchecked(tree.chess_move(edge).to_move(&tree.board));
            tree.forge_key_clash(&board, taken);
            clashing.push(edge);
        }
        assert!(clashing.len() > 4, "{} moves without a node", clashing.len());
        search_on_threads(&tree, threads, 20_000, 2, 16, &settings, &SharedNetwork::new(), usize::MAX);
        tree.check_positions();
        tree.check_refs();
        assert!(clashing.iter().all(|&edge| tree.child_index(root, edge) != Some(taken)), "a move took another position's node");
        assert!(tree.counts.key_clashes.load(Ordering::Relaxed) > 0, "no move came to a clashing entry");
        let copy = tree.compact(2, None, usize::MAX).expect("a copy without a memory limit");
        copy.check_positions();
        copy.check_refs();
    }
}

//a node's moves are held against its position's, not its key alone: two positions with one key differ in nothing else, and a move
//without a node leads to no key to look at
#[test]
fn an_audit_finds_a_node_that_holds_another_positions_move() {
    let settings = graph_settings(false);
    let mut tree = tree_for(START, &[], &settings);
    search_in_flight(&mut tree, 2_000, 1, &settings, &mut Network::new(), gather_with(&settings, None));
    SharedTree::from_tree(&tree).check_positions();
    let root = tree.root_index();
    let children: Vec<usize> = tree.nodes[root].edges().filter_map(|edge| tree.child_index(root, edge)).collect();
    let without_a_node = |&child: &usize| tree.nodes[child].edges().find(|&edge| tree.child_index(child, edge).is_none()).map(|edge| (child, edge));
    let (child, edge) = children.iter().find_map(without_a_node).expect("a move without a node");
    let another = tree.nodes[child].edges().find(|&another| another != edge).expect("another move");
    tree.moves[edge] = tree.moves[another];
    let shared = SharedTree::from_tree(&tree);
    let found = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| shared.check_positions())).expect_err("the audit missed it");
    assert!(found.downcast_ref::<String>().is_some_and(|message| message.contains("another position's moves")));
}

//cargo test --release kept_graph_stress -- --ignored --nocapture: games played on a kept graph for STRESS_SECONDS (default 60) as Searches
//plays them: each move searched by STRESS_THREADS calls in jitter (each gather joined by STRESS_HELPERS threads, as Searches' helpers
//join one), the root held then moved two plies, the rest freed by sweepers beside the next search, and under STRESS_LIMIT_MB the freed
//room given out again; every tree audited after its search, positions first. It looks for any other way than a key clash (above) to give
//a move another position's node. From TCEC game 54's position at its panic
#[test]
#[ignore]
fn kept_graph_stress() {
    const GAME_54: &str = "r7/8/5pkr/4p3/PpPpP1P1/1P4K1/5N2/R7 b - - 1 50";
    let seconds = stress_setting("STRESS_SECONDS", 60.0f64);
    let (threads, per_move) = (stress_setting("STRESS_THREADS", 8usize), stress_setting("STRESS_MOVE_VISITS", 30_000u32));
    let memory_limit = stress_setting("STRESS_LIMIT_MB", 48usize) * 1_000_000;
    let helpers = stress_setting("STRESS_HELPERS", 0usize);
    let settings = graph_settings(true);
    let network = SharedNetwork::new();
    let started = Instant::now();
    let (mut searches, mut games) = (0, 0);
    while started.elapsed().as_secs_f64() < seconds {
        let fen = [GAME_54, ROOKS, LOCKED_PAWNS, QUEEN_AND_PAWN, START][games % 5];
        games += 1;
        let mut tree = Arc::new(graph_shared_tree_after(fen, &[]));
        for _ in 0..80 {
            let target = tree.root().visits() + per_move;
            helped_search_on_threads(&tree, threads, helpers, target, 2, 16, &settings, &network, memory_limit);
            tree.quiet(|| tree.close());
            tree.join_sweepers();
            tree.audit();
            searches += 1;
            let line: Vec<usize> = tree.principal_variation().into_iter().take(2).collect();
            let follows = line.len() == 2
                && tree.child(tree.child(tree.root(), line[0]).expect("a node"), line[1]).is_some_and(|node| node.has_edges() && node.proof().is_none());
            if !follows {
                break;
            }
            let mut owned = Arc::into_inner(tree).expect("the last owner");
            owned.reopen();
            owned.hold_root(memory_limit);
            owned.move_root(&line);
            owned.drop_stale_leaves(&settings, None);
            if owned.gives_out_freed_room(memory_limit) && searches % 3 == 0 {
                owned = owned.compact(2, None, memory_limit).unwrap_or(owned);
            }
            owned.begin_search();
            tree = Arc::new(owned);
            tree.start_sweepers(2);
        }
        tree.quiet(|| tree.close());
        tree.join_sweepers();
    }
    println!("STRESS\t{games} games\t{searches} searches\t{threads} threads\t{helpers} helpers\t{per_move} visits a move\tlimit {memory_limit}");
}

fn stress_setting<T: std::str::FromStr>(name: &str, default: T) -> T {
    std::env::var(name).ok().map_or(default, |value| value.parse().unwrap_or_else(|_| panic!("{name}={value}: not a number")))
}

//Tree's a_position_whose_key_another_holds_gets_a_node_of_its_own
#[test]
fn a_trees_position_whose_key_another_holds_gets_a_node_of_its_own() {
    let settings = graph_settings(false);
    let mut tree = tree_for(START, &[], &settings);
    search_in_flight(&mut tree, 60, 1, &settings, &mut Network::new(), gather_with(&settings, None));
    let root = tree.root_index();
    let taken = tree.nodes[root].edges().find_map(|edge| tree.child_index(root, edge)).expect("a move with a node");
    let clashing: Vec<usize> = tree.nodes[root].edges().filter(|&edge| tree.child_index(root, edge).is_none()).collect();
    assert!(clashing.len() > 4, "{} moves without a node", clashing.len());
    for &edge in &clashing {
        let mut board = tree.board.clone();
        board.play_unchecked(tree.chess_move(edge).to_move(&tree.board));
        let entry = graph_key(position_key(&board), u32::from(halfmove_count(board.halfmoves())));
        tree.graph.as_mut().expect("the graph").table.insert(entry, taken as u32);
    }
    search_in_flight(&mut tree, 20_000, 2, &settings, &mut Network::new(), gather_with(&settings, None));
    assert!(clashing.iter().all(|&edge| tree.child_index(root, edge) != Some(taken)), "a move took another position's node");
    SharedTree::from_tree(&tree).check_positions();
}

//a call far from the limit descends without reserving room, and one near it reserves for every descent: the search is the same
//either way, and many calls at once together stay within the limit
#[test]
fn a_search_far_from_its_memory_limit_is_the_search_without_one() {
    let settings = settings(true);
    let far = 1 << 30;
    let (limited, unlimited) = (shared_tree_after(START, &[]), shared_tree_after(START, &[]));
    assert!(limited.free_descents(far) > 1_000 && limited.free_descents(100_000) == 0);
    shared_in_flight(&limited, 3_000, 2, &settings, None, &SharedNetwork::new(), far);
    shared_in_flight(&unlimited, 3_000, 2, &settings, None, &SharedNetwork::new(), usize::MAX);
    assert_eq!(limited.reserved_bytes(), 0);
    assert_same_trees(&unlimited.to_tree(), &limited.to_tree());

    let crowded_limit = 2_000_000;
    let crowded = shared_tree_after(START, &[]);
    search_on_threads(&crowded, 24, 1_000_000, 2, 64, &settings, &SharedNetwork::new(), crowded_limit);
    assert!(crowded.is_full() && crowded.pending() == 0 && crowded.allocated_bytes() <= crowded_limit);
    assert_eq!(crowded.reserved_bytes(), 0);
}

#[test]
fn the_shared_cache_gives_back_what_threads_put_in() {
    let cache = SharedCache::new(1 << 16);
    let priors = |key: u64| -> Vec<f32> { (0..37).map(|index| (key % 1000 + index) as f32).collect() };
    std::thread::scope(|scope| {
        for worker in 0..4u64 {
            let (cache, priors) = (&cache, &priors);
            scope.spawn(move || {
                let mut found = Vec::new();
                for turn in 0..5_000u64 {
                    let key = mix(turn * 4 + worker);
                    cache.insert(key, key as u32, &priors(key), key as f32);
                    let value = cache.get(key, key as u32, &mut found).expect("the answer just inserted");
                    assert_eq!((found.clone(), value), (priors(key), key as f32));
                }
            });
        }
    });
    let mut found = Vec::new();
    for key in 0..4 * 5_000u64 {
        let key = mix(key);
        assert_eq!(cache.get(key, key as u32, &mut found), Some(key as f32));
        assert_eq!(found, priors(key));
        //another position with the key is not given this one's answer
        assert_eq!(cache.get(key, !(key as u32), &mut found), None);
    }
    cache.clear();
    assert!(cache.get(mix(0), mix(0) as u32, &mut found).is_none());
}

fn edges_of(tree: &SharedTree, line: &[PackedMove]) -> Vec<usize> {
    let mut node = tree.root_index();
    line.iter()
        .map(|&played| {
            let edge = tree.node(node).edges().find(|&edge| tree.chess_move(edge) == played).expect("the line's move");
            node = tree.child_index(tree.node(node), edge).expect("the line's node");
            edge
        })
        .collect()
}

//tests.rs advanced() on a SharedTree, with the walk stopped or not: the root moves one move, then the rest, and the garbage is freed
fn shared_advanced(
    tree: &SharedTree,
    line: &[PackedMove],
    threads: usize,
    walk_stopped: bool,
    settings: &SearchSettings,
    tables: Option<&Tables>,
) -> SharedTree {
    let mut advanced = SharedTree::from_tree(&tree.to_tree());
    let edges = edges_of(&advanced, line);
    let mut node = advanced.root_index();
    let places: Vec<u16> = edges
        .iter()
        .map(|&edge| {
            let place = (edge - advanced.node(node).edges().start) as u16;
            node = advanced.child_index(advanced.node(node), edge).expect("the line's node");
            place
        })
        .collect();
    advanced.move_root(&edges[..1]);
    let (never, always) = (AtomicBool::new(false), AtomicBool::new(true));
    let candidates = advanced.stale_candidates(threads, if walk_stopped { &always } else { &never });
    let rest = edges_of(&advanced, &line[1..]);
    advanced.move_root(&rest);
    assert!(advanced.root().proof().is_none(), "a root is never proven");
    match candidates {
        Some(candidates) => advanced.drop_stale_candidates(&places[1..], &candidates, settings, tables),
        None => advanced.drop_stale_leaves(settings, tables),
    }
    advanced.drain();
    advanced
}

//a tree whose garbage was all freed holds what the root reaches and nothing else
fn check_drained(tree: &SharedTree) {
    tree.check_refs();
    assert_eq!(tree.in_use(), tree.reachable(), "room in use that the root does not reach");
    if let Some(entries) = tree.table_entries() {
        assert_eq!(entries, tree.reachable().nodes, "table entries of nodes the root does not reach");
    }
}

//the root moved and the stale leaves dropped as a Tree's reuse does: before, halfway through and after the garbage is freed, the
//tree the root reaches is the Tree's compacted one
fn assert_moved_as_compacted(old: &Tree, moved: SharedTree) {
    assert_same_trees(old, &moved.to_reachable_tree());
    moved.check_refs();
    moved.reclaim(7);
    assert_same_trees(old, &moved.to_reachable_tree());
    moved.check_refs();
    moved.drain();
    assert_same_trees(old, &moved.to_reachable_tree());
    check_drained(&moved);
}

#[test]
fn moving_the_root_then_draining_leaves_the_tree_a_compacted_one_is() {
    let tables = tables();
    let (mut lines, mut stale, mut proven) = (0, 0, 0);
    //a draw of 0.5 takes as much from a parent as it leaves it: 0.35 tells which of the two a sign took
    let cases: Vec<_> = cases(&tables).into_iter().flat_map(|case| [(case, 0.5), (case, 0.35)]).collect();
    for ((fen, moves, simulations, certainty, tables), draw) in cases {
        let settings = SearchSettings { draw, ..settings(certainty) };
        let mut tree = tree_after(fen, moves);
        search(&mut tree, simulations, usize::MAX, &settings, tables, &mut Network::new());
        let shared = shared_tree_after(fen, moves);
        shared_in_flight(&shared, simulations, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
        assert_eq!(tree.root().visit_count, shared.root().visits());
        for line in reusable_lines(&tree) {
            let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
            let mut old = copied(&tree);
            stale += reused_move_by_move(&mut old, &line_moves, &settings, tables);

            let mut at_once = SharedTree::from_tree(&shared.to_tree());
            at_once.move_root(&edges_of(&at_once, &line_moves));
            at_once.drop_stale_leaves(&settings, tables);
            assert_moved_as_compacted(&old, at_once);
            for (threads, walk_stopped) in [(1, false), (1, true), (4, false), (4, true)] {
                let advanced = shared_advanced(&shared, &line_moves, threads, walk_stopped, &settings, tables);
                assert_same_trees(&old, &advanced.to_reachable_tree());
                check_drained(&advanced);
            }
            let mut moved = SharedTree::from_tree(&shared.to_tree());
            moved.move_root(&edges_of(&moved, &line_moves[..1]));
            let never = AtomicBool::new(false);
            assert_eq!(moved.stale_candidates(4, &never), moved.stale_candidates(1, &never));
            lines += 1;
            proven += proven_nodes(&old);
        }
    }
    assert!(lines >= 15 && stale > 0 && proven > 0, "{lines} lines, {stale} stale leaves, {proven} proven nodes");
}

#[test]
fn moving_the_root_of_a_tree_with_transpositions_then_draining_leaves_the_tree_a_compacted_one_is() {
    let tables = tables();
    let mut lines = 0;
    for (fen, moves, simulations, certainty, tables) in cases(&tables) {
        let settings = graph_settings(certainty);
        let mut tree = tree_for(fen, moves, &settings);
        search(&mut tree, simulations, usize::MAX, &settings, tables, &mut Network::new());
        for line in reusable_lines(&tree) {
            let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
            let mut old = copied(&tree);
            old.play_line(&line);
            old.drop_stale_leaves(&settings, tables);

            //a graph is not copied by from_tree: the search is made again, as the tree's was
            let mut shared = shared_tree_as_tree(fen, moves, &settings);
            shared_in_flight(&shared, simulations, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
            assert_same_trees(&tree, &shared.to_tree());
            shared.move_root(&edges_of(&shared, &line_moves));
            shared.drop_stale_leaves(&settings, tables);
            assert_moved_as_compacted(&old, shared);
            lines += 1;
        }
    }
    assert!(lines >= 15, "{lines} lines");
}

//a proof hides the leaves below it from the stale walk unless it is the new root
#[test]
fn proven_nodes_hide_stale_leaves_from_a_shared_trees_advance_as_from_the_walk() {
    let settings = settings(true);
    let mut tree = tree_after(LOCKED_PAWNS, &[]);
    search(&mut tree, 10_000, usize::MAX, &settings, None, &mut Network::new());
    let (line, path) = reusable_lines(&tree)
        .into_iter()
        .filter(|line| line.len() == 2)
        .find_map(|line| {
            let mut moved = copied(&tree);
            moved.move_root(&line);
            let mut stale = Vec::new();
            moved.find_stale_leaves(&mut vec![moved.root], &mut Vec::new(), &settings, None, false, &mut stale);
            stale.into_iter().find(|path| path.len() >= 3).map(|path| (line, path))
        })
        .expect("a stale leaf two nodes below a reusable line");
    let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
    let draw = Proof { outcome: Outcome::Draw, value: 0.5, plies: 0 };
    for proven in [path[0], path[1]] {
        let mut proved = copied(&tree);
        proved.nodes[proven].proof = Some(draw);
        let mut walked = copied(&proved);
        walked.play_line(&line);
        walked.drop_stale_leaves(&settings, None);
        let advanced = shared_advanced(&SharedTree::from_tree(&proved), &line_moves, 4, false, &settings, None);
        assert_same_trees(&walked, &advanced.to_reachable_tree());
    }
}

#[test]
fn a_closed_tree_gathers_nothing() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let mut tree = shared_tree_after(START, &[]);
    shared_in_flight(&tree, 200, 1, &settings, None, &network, usize::MAX);
    let round = Round { id: 0, leaves: 8, simulations: 24, collisions: 8, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let gathered = |tree: &SharedTree| tree.gather(&round, &settings, None, Some(&network.cache), &mut Vec::new()).len();
    assert!(gathered(&tree) > 0);
    tree.close();
    assert_eq!(gathered(&tree), 0);
    tree.reopen();
    assert!(gathered(&tree) > 0);
}

#[test]
fn rounds_without_leaves_queue_nothing() {
    let tree = shared_tree_after(START, &[]);
    for round in 0..10_000 {
        tree.queue(round, Vec::new());
    }
    assert_eq!(tree.queued_rounds(), 0);
}

#[test]
fn proofs_made_after_the_leaves_were_visited_rewrite_the_sums_as_tree_does() {
    //a draw worth less the second time, so that a stalemate's proof rewrites what its visits scored
    let (without, with) = (settings(false), SearchSettings { draw: 0.3, ..settings(true) });
    for fen in [MATE_IN_TWO, KING_AND_ROOK, CORNERED_KING] {
        let mut old = tree_after(fen, &[]);
        search_in_flight(&mut old, 3_000, 1, &without, &mut Network::new(), gather_with(&without, None));
        search_in_flight(&mut old, 8_000, 1, &with, &mut Network::new(), gather_with(&with, None));
        let new = shared_tree_after(fen, &[]);
        shared_in_flight(&new, 3_000, 1, &without, None, &SharedNetwork::new(), usize::MAX);
        shared_in_flight(&new, 8_000, 1, &with, None, &SharedNetwork::new(), usize::MAX);
        assert_same_trees(&old, &new.to_tree());
        assert!(proven_nodes(&old) > 0, "{fen}");
    }
}

#[test]
fn tables_met_after_the_leaves_were_visited_prove_them_as_tree_does() {
    let Some(tables) = tables() else {
        eprintln!("no syzygy tables: the ending they score is left out");
        return;
    };
    let settings = settings(true);
    let mut old = tree_after(PAWNS_AND_ROOKS, &[]);
    search_in_flight(&mut old, 4_000, 1, &settings, &mut Network::new(), gather_with(&settings, None));
    let before = proven_nodes(&old);
    search_in_flight(&mut old, 12_000, 1, &settings, &mut Network::new(), gather_with(&settings, Some(&tables)));
    let new = shared_tree_after(PAWNS_AND_ROOKS, &[]);
    shared_in_flight(&new, 4_000, 1, &settings, None, &SharedNetwork::new(), usize::MAX);
    shared_in_flight(&new, 12_000, 1, &settings, Some(&tables), &SharedNetwork::new(), usize::MAX);
    assert_same_trees(&old, &new.to_tree());
    assert!(proven_nodes(&old) > before + 5);
}

//a leaf taken after the close would return its round to a search already gone from Searches
#[test]
fn a_call_takes_no_leaf_once_its_search_has_ended() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let round = Round { id: 0, leaves: 30_000, simulations: 200_000, collisions: 150_000, visit_limit: u32::MAX, memory_limit: usize::MAX };
    //the close lands between two descents depending on the threads' timing: a few tries
    for _ in 0..8 {
        let tree = shared_tree_after(START, &[]);
        shared_in_flight(&tree, 20_000, 2, &settings, None, &network, usize::MAX);
        let (gathered, at_close) = std::thread::scope(|scope| {
            let gathering = scope.spawn(|| tree.gather(&round, &settings, None, Some(&network.cache), &mut Vec::new()).len());
            std::thread::sleep(Duration::from_millis(5));
            let at_close = tree.quiet(|| {
                tree.close();
                tree.pending()
            });
            (gathering.join().expect("a thread"), at_close)
        });
        assert!(gathered < round.leaves as usize, "the call ended before the search did: {gathered} leaves");
        assert_eq!(tree.pending(), at_close, "leaves taken after the close");
    }
}

//timing: a few tries, as the machine may be busy
#[test]
fn a_thread_that_wants_the_tree_to_itself_waits_for_a_descent_not_a_call() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let tree = shared_tree_after(START, &[]);
    shared_in_flight(&tree, 20_000, 2, &settings, None, &network, usize::MAX);
    let round = Round { id: 0, leaves: 30_000, simulations: 200_000, collisions: 150_000, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let a_fraction = |wait: Duration, call: Duration| wait * 4 < call && call > Duration::from_millis(30);
    let mut tries = Vec::new();
    for _ in 0..5 {
        let (call, wait) = std::thread::scope(|scope| {
            let gathering = scope.spawn(|| {
                let started = Instant::now();
                tree.gather(&round, &settings, None, Some(&network.cache), &mut Vec::new());
                started.elapsed()
            });
            std::thread::sleep(Duration::from_millis(5));
            let started = Instant::now();
            tree.quiet(|| ());
            let waited = started.elapsed();
            (gathering.join().expect("a thread"), waited)
        });
        tries.push((wait, call));
        if a_fraction(wait, call) {
            break;
        }
    }
    let &(wait, call) = tries.last().expect("a try");
    let gave_way = tree.counts.gave_way.load(Ordering::Relaxed);
    assert!(gave_way > 0 && a_fraction(wait, call), "waits and calls {tries:?}, gave way {gave_way} times");
}

fn graph_settings(certainty: bool) -> SearchSettings {
    SearchSettings { transpositions: true, ..settings(certainty) }
}

//a Tree for the settings
fn tree_for(fen: &str, moves: &[&str], settings: &SearchSettings) -> Tree {
    tree_after(fen, moves).with_transpositions(settings.transpositions)
}

//a SharedTree for the settings whose lists are made solid early and in batches (shared_tree_after): small trees with many solid nodes
fn shared_tree_for(fen: &str, moves: &[&str], settings: &SearchSettings) -> SharedTree {
    shared_tree_after(fen, moves).with_transpositions(settings.transpositions)
}

//a SharedTree for the settings to hold against a Tree. With transpositions a solid node's moves take their positions' nodes
//(Tree's link_known_moves), so its lists are made solid when Tree's are: at SOLID_TREE_THRESHOLD visits, before the next descent
fn shared_tree_as_tree(fen: &str, moves: &[&str], settings: &SearchSettings) -> SharedTree {
    let tree = shared_tree_for(fen, moves, settings);
    if settings.transpositions { tree.with_solid_links(SOLID_TREE_THRESHOLD, 1) } else { tree }
}

fn graph_tree_after(fen: &str, moves: &[&str]) -> Tree {
    tree_for(fen, moves, &graph_settings(false))
}

fn graph_shared_tree_after(fen: &str, moves: &[&str]) -> SharedTree {
    shared_tree_as_tree(fen, moves, &graph_settings(false))
}

fn check_graph(tree: &Tree) -> usize {
    let graph = tree.graph.as_ref().expect("a tree with transpositions");
    assert_eq!(graph.halfmoves.len(), tree.nodes.len(), "a fifty-move count for every node");
    let mut incoming = vec![0u32; tree.nodes.len()];
    let (mut seen, mut order) = (vec![false; tree.nodes.len()], vec![tree.root_index()]);
    seen[tree.root_index()] = true;
    while let Some(id) = order.pop() {
        let node = &tree.nodes[id];
        assert_eq!(node.in_flight, 0, "a node with simulations in flight after the search");
        let mut moves = 0;
        if !listed(node.children) {
            let first = (node.children & !SOLID) as usize;
            let slots = &tree.slots[first..first + node.edges().len()];
            assert!(slots.iter().all(|slot| slot.child != NO_NODE || slot.visits == 0), "a move without a node, visited");
        }
        for (_, link) in tree.linked(id) {
            let child = tree.link_child(link);
            moves += tree.move_visits(link);
            incoming[child as usize] += 1;
            //what selection reads of the move in its node's place
            let (slot, proof) = (tree.slot(link), tree.nodes[child as usize].proof);
            assert_eq!(slot.pending, 0, "a move with simulations waiting through it after the search");
            assert!(slot.visits == 0 || slot.mean != NO_MEAN, "a visited move that holds no mean");
            assert!(!slot.lost || proof.is_some_and(|proof| proof.outcome == Outcome::Loss), "a move that holds an unproven node as lost");
            //a move that has learnt of the loss holds its score, and is passed over from then on
            assert!(!slot.lost || proof.is_some_and(|proof| slot.mean == proof.value as f32), "a lost move's mean of {}", slot.mean);
            let filter = repeat_filter(tree.node_keys[child as usize], graph.halfmoves[child as usize]);
            assert_eq!(slot.repeats, filter, "a move's filter of its node's repeats");
            if !std::mem::replace(&mut seen[child as usize], true) {
                order.push(child as usize);
            }
        }
        //a root's proof is dropped: the visits it stopped with belong to no move
        if node.has_edges() && node.proof.is_none() && id != tree.root_index() {
            //a path's repeat that ends at the node is its visit too
            assert!(node.visit_count > moves, "visits of an unproven node: its evaluation's, its repeats' and its moves'");
        }
        if node.visit_count > 0 {
            let mean = node.mean_score();
            assert!((-1e-9..=1.0 + 1e-9).contains(&mean), "a mean of {mean}");
        }
    }
    for (&entry, &id) in &graph.table {
        assert_eq!(graph_key(tree.node_keys[id as usize], u32::from(graph.halfmoves[id as usize])), entry, "a node under another key");
    }
    assert_eq!(graph.table.len(), tree.nodes.len(), "nodes the table does not have, or one position made twice");
    incoming.iter().filter(|&&moves| moves > 1).count()
}

//the moves of nodes that still keep a list which a pass gave their position's node, and which have had no visit of their own
fn given_in_lists(tree: &Tree) -> usize {
    let given = |id: usize| {
        let known = |link: u32| tree.own_visits(link) == 0 && tree.nodes[tree.link_child(link) as usize].visit_count > 0;
        tree.linked(id).filter(|&(_, link)| known(link)).count()
    };
    (0..tree.nodes.len()).filter(|&id| tree.nodes[id].known_passes > 0 && listed(tree.nodes[id].children)).map(given).sum()
}

//a search with transpositions on one thread against Tree's, with `base`'s settings: the same rounds' boards and the same tree,
//number for number (the means its moves hold too), and as many evaluations as boards. Returns the nodes that several moves lead
//to, the moves that passes gave their position's node behind a move without one, the nodes that have had more than one pass,
//and the moves given a node in lists
fn one_thread_searches_a_graph_as_tree_does(base: SearchSettings) -> (usize, usize, usize, usize) {
    let tables = tables();
    let (mut shared, mut known, mut passed_again, mut in_lists) = (0, 0, 0, 0);
    //the kings and the blocked pawn as well, the smallest position in which selection came to weigh a move that a solid node's
    //pass gave a node behind one without, and the queen ending, whose nodes come to their later passes
    let more = [(KINGS_AND_A_BLOCKED_PAWN, &[][..], 2_000, false, None), (QUEEN_AND_PAWN, &[][..], 3_000, false, None)];
    for (fen, moves, simulations, certainty, tables) in cases(&tables).into_iter().chain(more) {
        let settings = SearchSettings { certainty, ..base };
        for in_flight in [1, 2, 3] {
            let mut old = tree_for(fen, moves, &settings);
            let old_rounds =
                search_in_flight(&mut old, simulations, in_flight, &settings, &mut Network::new(), gather_with(&settings, tables));
            let new = shared_tree_as_tree(fen, moves, &settings);
            let new_rounds = shared_in_flight(&new, simulations, in_flight, &settings, tables, &SharedNetwork::new(), usize::MAX);
            assert!(old_rounds == new_rounds, "{fen}, {in_flight} in flight: the rounds' boards");
            assert_eq!(new.counts.orphans.load(Ordering::Relaxed), 0);
            let boards: usize = new_rounds.iter().map(|boards| boards.len() / TOKENS_PER_BOARD).sum();
            assert_eq!(new.evaluations(), boards as u64, "the leaves sent to the network");
            //the move choice too, whose ties a node's own mean breaks
            let new_line: Vec<PackedMove> = new.principal_variation().into_iter().map(|edge| new.chess_move(edge)).collect();
            let old_line: Vec<PackedMove> = old.principal_variation().into_iter().map(|edge| old.chess_move(edge)).collect();
            assert_eq!(new_line, old_line);
            assert_same_trees(&old, &new.to_tree());
            shared += check_graph(&old);
            known += known_before_visited(&old);
            passed_again += old.nodes.iter().filter(|node| node.known_passes > 1).count();
            in_lists += given_in_lists(&old);
        }
    }
    (shared, known, passed_again, in_lists)
}

//a node's passes and its selection are the same whether its moves with a node are a list or slots: a SharedTree that makes its
//lists solid at 8 visits, two at a time, searches as a Tree that makes them solid at SOLID_TREE_THRESHOLD, number for number
#[test]
fn a_graph_is_searched_alike_whenever_its_lists_are_made_solid() {
    for (fen, moves) in [(START, OPENING), (LOCKED_PAWNS, &[][..]), (QUEEN_AND_PAWN, &[][..]), (KINGS_AND_A_BLOCKED_PAWN, &[][..])] {
        for certainty in [false, true] {
            let settings = SearchSettings { draw: 0.35, ..graph_settings(certainty) };
            let mut old = tree_for(fen, moves, &settings);
            let old_rounds = search_in_flight(&mut old, 4_000, 2, &settings, &mut Network::new(), gather_with(&settings, None));
            let new = shared_tree_for(fen, moves, &settings);
            let new_rounds = shared_in_flight(&new, 4_000, 2, &settings, None, &SharedNetwork::new(), usize::MAX);
            assert!(old_rounds == new_rounds, "{fen}: the rounds' boards");
            assert_same_trees(&old, &new.to_tree());
            let (lists, solids) = new.lists_and_solids();
            assert!(lists > 0 && solids > old.slots.len() / 20, "{lists} lists, {solids} solid");
        }
    }
}

//list nodes' passes beside other threads: a tree that keeps its lists to SOLID_TREE_THRESHOLD visits and makes them solid in
//batches, as the engine's does. Moves are given nodes in lists, every list is in its moves' order with one link a move
//(check_refs), and the sums hold
#[test]
fn list_nodes_passes_on_many_threads_keep_every_nodes_sum() {
    for (fen, moves) in [(LOCKED_PAWNS, &[][..]), (QUEEN_AND_PAWN, &[][..]), (START, OPENING)] {
        for (threads, certainty) in [(8, false), (24, true)] {
            let settings = SearchSettings { draw: 0.35, ..graph_settings(certainty) };
            let start = tree_after(fen, moves);
            let tree = SharedTree::new(start.board, start.keys).with_transpositions(true);
            search_on_threads(&tree, threads, 12_000, 2, 16, &settings, &SharedNetwork::new(), usize::MAX);
            assert_eq!(tree.pending(), 0);
            check_after_search(&tree, &settings, false);
            let given = given_in_lists(&tree.to_tree());
            assert!(fen == START || given > 0, "{fen} on {threads} threads: no move given a node in a list");
        }
    }
}

//a draw of 0.35 as well: a repeat's visit is scored for the side that moved, which a draw of 0.5 does not tell from the other's.
//The searches are long enough for solid nodes, whose moves take the nodes their positions have, in more than one pass
#[test]
fn one_thread_with_transpositions_searches_as_tree_does() {
    for draw in [0.5, 0.35] {
        let found = one_thread_searches_a_graph_as_tree_does(SearchSettings { draw, ..graph_settings(false) });
        let all = found.0 > 0 && found.1 > 0 && found.2 > 0 && found.3 > 0;
        assert!(all, "(nodes shared, moves given a node, nodes of several passes, moves given in lists): {found:?}");
    }
}

const FIRST_LINE: [&str; 3] = ["a2a3", "a7a6", "h2h3"];
const SECOND_LINE: [&str; 3] = ["h2h3", "a7a6", "a2a3"];

//the nodes (the root first) and the links of the line's moves, made as needed; a node it makes moves for favours the `favoured` move
fn graph_line(tree: &mut Tree, line: &[&str], favoured: &[&str]) -> (Vec<usize>, Vec<u32>) {
    let (mut board, mut node) = (tree.board.clone(), tree.root_index());
    let (mut nodes, mut links) = (vec![node], Vec::new());
    let uci_move = |board: &Chess, uci: &str| uci.parse::<UciMove>().expect("a uci move").to_move(board).expect("a legal move");
    for (&played, &favourite) in line.iter().zip(favoured) {
        if !tree.nodes[node].has_edges() {
            let (moves, favourite) = (board.legal_moves(), uci_move(&board, favourite));
            let priors: Vec<f32> = moves.iter().map(|&chess_move| if chess_move == favourite { 0.97 } else { 0.03 / 20.0 }).collect();
            tree.expand(node, &moves, &priors);
        }
        let played = uci_move(&board, played);
        let edge = tree.nodes[node].edges().find(|&edge| tree.chess_move(edge).to_move(&board) == played).expect("a move of the node");
        board.play_unchecked(played);
        let (child, link) = tree.child_node(node, edge, NO_LINK, &board, false);
        node = child;
        nodes.push(child);
        links.push(link);
    }
    (nodes, links)
}

//two move orders to one position, whose node is proven by the first line's descent only: the second line's node before it has a winning
//move to it, and is not proven. Returns the tree and the second line's nodes
fn proven_after_the_first_of_two_lines() -> (Tree, Vec<usize>) {
    let mut tree = graph_tree_after(START, &[]);
    let (second, second_links) = graph_line(&mut tree, &SECOND_LINE, &SECOND_LINE);
    let (first, first_links) = graph_line(&mut tree, &FIRST_LINE, &FIRST_LINE);
    assert_eq!(first[3], second[3], "one node for the position");
    for (nodes, links, extra) in [(&first, &first_links, 0), (&second, &second_links, 1)] {
        for (depth, (&node, &link)) in nodes[1..].iter().zip(links).enumerate() {
            let visits = [3, 2, 1][depth] + extra;
            (tree.nodes[node].visit_count, tree.nodes[node].value_sum) = (visits, f64::from(visits) / 2.0);
            //the move's own visits, at its node's mean
            (tree.slot_mut(link).visits, tree.slot_mut(link).mean) = (visits, 0.5);
        }
    }
    (tree.nodes[0].visit_count, tree.nodes[0].value_sum) = (20, 10.0);
    tree.prove(&first, Proof { outcome: Outcome::Win, value: 1.0, plies: 0 });
    tree.propagate_proofs(&first);
    (tree, second)
}

fn one_round(visit_limit: u32) -> Round {
    Round { id: 0, leaves: 1, simulations: 1, collisions: 1, visit_limit, memory_limit: usize::MAX }
}

//the moves that hold their node as a proven loss
fn lost_moves(tree: &Tree) -> usize {
    (0..tree.nodes.len()).map(|node| tree.linked(node).filter(|&(_, link)| tree.slot(link).lost).count()).sum()
}

//two move orders to one position, whose node the first line proves a loss for the side that moves into it. The first line's move
//has learnt so; the second line's learns when a descent meets the node through it: until then selection picks it by the mean it
//holds, and from then on passes it over. A SharedTree's descent leaves the Tree's tree
#[test]
fn a_move_learns_of_a_proven_loss_when_a_descent_meets_its_node() {
    let settings = graph_settings(true);
    let mut tree = graph_tree_after(START, &[]);
    let (second, second_links) = graph_line(&mut tree, &SECOND_LINE, &SECOND_LINE);
    let (first, first_links) = graph_line(&mut tree, &FIRST_LINE, &FIRST_LINE);
    for (nodes, links, extra) in [(&first, &first_links, 0), (&second, &second_links, 1)] {
        for (depth, (&node, &link)) in nodes[1..].iter().zip(links).enumerate() {
            let visits = [3, 2, 1][depth] + extra;
            (tree.nodes[node].visit_count, tree.nodes[node].value_sum) = (visits, f64::from(visits) / 2.0);
            (tree.slot_mut(link).visits, tree.slot_mut(link).mean) = (visits, 0.5);
        }
    }
    (tree.nodes[0].visit_count, tree.nodes[0].value_sum) = (20, 10.0);
    tree.prove(&first, Proof { outcome: Outcome::Loss, value: 0.0, plies: 2 });
    let first_edges: Vec<usize> = first_links.iter().map(|&link| link as usize).collect();
    tree.learn_proofs(&first, &first_edges);
    let (parent, to_the_loss) = (second[2], second_links[2]);
    assert!(tree.slot(first_links[2]).lost && !tree.slot(to_the_loss).lost, "the move that met the proof holds it, the other not yet");
    let losing = tree.nodes[parent].edges().find(|&edge| tree.link_of(parent, edge) == to_the_loss).expect("the move's edge");
    assert_eq!(tree.select_edge(parent, &settings, None).0, losing, "a move that has not learnt of the loss is picked by its mean");
    let shared = SharedTree::from_tree(&tree);

    assert_eq!(tree.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()), 0);
    assert!(tree.slot(to_the_loss).lost, "the descent met the proven node through the move");
    assert_ne!(tree.select_edge(parent, &settings, None).0, losing, "a move that holds its node as lost is passed over");
    assert!(shared.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()).is_empty());
    assert_same_trees(&tree, &shared.to_tree());
}

//while leaves wait for the network, every move counts the simulations that wait through it, as every node does: selection weighs
//a move by its own count. The counts are the waiting leaves' paths' (a round's collisions are taken off when its gather ends),
//the same in both trees, and none is left once the leaves are finished
#[test]
fn a_move_counts_the_simulations_that_wait_through_it() {
    let settings = graph_settings(false);
    let (mut old, mut network) = (graph_tree_after(START, OPENING), Network::new());
    search_in_flight(&mut old, 3_000, 1, &settings, &mut network, gather_with(&settings, None));
    let (new, new_network) = (graph_shared_tree_after(START, OPENING), SharedNetwork::new());
    shared_in_flight(&new, 3_000, 1, &settings, None, &new_network, usize::MAX);
    let round = Round { id: 1 << 40, leaves: 24, simulations: 1_000, collisions: 8, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let (mut old_boards, mut new_boards) = (Vec::new(), Vec::new());
    let waiting = old.gather(&round, &settings, None, Some(&network.cache), &mut old_boards);
    let leaves = new.gather(&round, &settings, None, Some(&new_network.cache), &mut new_boards);
    assert!(waiting >= 8 && old_boards == new_boards, "{waiting} leaves wait");
    new.queue(round.id, leaves);
    assert_same_trees(&old, &new.to_tree());
    //each waiting leaf's path, as its nodes and the places of the moves between them
    let mut through = vec![HashMap::<usize, u16>::new(); old.nodes.len()];
    for leaf in old.pending.iter().flat_map(|(_, leaves)| leaves) {
        for (&node, &link) in leaf.path.iter().zip(&leaf.edges) {
            let link = old.current_link(node, link as u32);
            let place = old.linked(node).find(|&(_, named)| named == link).expect("the path's move").0;
            *through[node].entry(place).or_default() += 1;
        }
    }
    let mut shared_paths = 0;
    for node in 0..old.nodes.len() {
        for (place, link) in old.linked(node) {
            let expected = through[node].get(&place).copied().unwrap_or(0);
            assert_eq!(old.slot(link).pending, expected, "node {node}'s move {place}");
            shared_paths += usize::from(expected > 1);
        }
    }
    assert!(shared_paths > 0, "no move with two leaves waiting through it");
    finish_leaves(&mut old, round.id, &old_boards, &settings, &mut network);
    finish_round(&new, round.id, &new_boards, &settings, &new_network);
    assert_same_trees(&old, &new.to_tree());
    check_graph(&old);
}

#[test]
fn a_descent_to_a_proven_node_proves_its_other_parents_in_a_graph() {
    let settings = graph_settings(true);
    let (mut tree, second) = proven_after_the_first_of_two_lines();
    let parent = second[2];
    assert!(tree.nodes[parent].proof.is_none() && tree.proof_from_moves(parent).is_some(), "a parent the proof has not reached");
    let shared = SharedTree::from_tree(&tree);
    let visits = tree.nodes[second[3]].visit_count;

    assert_eq!(tree.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()), 0);
    assert_eq!(tree.nodes[second[3]].visit_count, visits + 1, "the descent reached the proven node");
    let proof = tree.nodes[parent].proof.expect("the parent proven by the descent");
    assert_eq!((proof.outcome, proof.value, proof.plies), (Outcome::Loss, 0.0, 1));
    assert!(tree.nodes[second[1]].proof.is_none(), "a grandparent with moves unproven stays so");

    assert!(shared.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()).is_empty());
    assert_same_trees(&tree, &shared.to_tree());

    let (mut tree, _) = proven_after_the_first_of_two_lines();
    tree.gather(&one_round(1_000), &SearchSettings { certainty: false, ..settings }, None, None, &mut Vec::new());
    assert!(tree.nodes[parent].proof.is_none(), "no proofs without certainty");
}

//a node proven up the path, after the backup went through the move to it, leaves that move the proven score and takes the mean
//the move held out of the sum above: the descent meets the proven node, backs up, and only then is the node before it proven a
//loss (a_descent_to_a_proven_node_proves_its_other_parents_in_a_graph). Selection passes that move over from then on, so no
//later descent would correct it. The move that met the proven node holds its score too. A SharedTree's descent leaves the
//Tree's tree
#[test]
fn a_move_holds_the_proven_score_of_a_node_proven_up_its_path() {
    let settings = graph_settings(true);
    let (mut tree, second) = proven_after_the_first_of_two_lines();
    let (above, parent, met) = (second[1], second[2], second[3]);
    let link_to = |tree: &Tree, from: usize, to: usize| {
        tree.linked(from).map(|(_, link)| link).find(|&link| tree.link_child(link) as usize == to).expect("the line's move")
    };
    let visits_before = tree.slot(link_to(&tree, above, parent)).visits;
    assert_eq!(tree.slot(link_to(&tree, above, parent)).mean, 0.5, "the move's mean before the descent");
    let shared = SharedTree::from_tree(&tree);

    assert_eq!(tree.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()), 0);
    let proof = tree.nodes[parent].proof.expect("the node proven by the descent");
    assert_eq!((proof.outcome, proof.value), (Outcome::Loss, 0.0));
    let to_parent = *tree.slot(link_to(&tree, above, parent));
    assert!(to_parent.lost && to_parent.visits == visits_before + 1, "the move the descent went by, with its visit");
    assert_eq!(to_parent.mean, 0.0, "the move to the node proven up the path holds its proven score");
    //the node above: one visit of its own at 0.5, and the move's visits at the proven score, with none of the mean of before
    assert_eq!(tree.nodes[above].value_sum, 0.5 + f64::from(to_parent.visits), "the sum above the proven node");
    let met_proof = tree.nodes[met].proof.expect("the node the descent met");
    assert_eq!(tree.slot(link_to(&tree, parent, met)).mean, met_proof.value as f32, "the move that met a proven node holds its score");

    assert!(shared.gather(&one_round(1_000), &settings, None, None, &mut Vec::new()).is_empty());
    assert_same_trees(&tree, &shared.to_tree());
}

//whether the side to move loses by force within `plies` plies: a checkmate it is in counts, a draw by the fifty-move rule or on material
//does not (repetitions are left out)
fn loses_within(board: &Chess, plies: u32) -> bool {
    if board.is_checkmate() {
        return true;
    }
    if plies == 0 || board.halfmoves() >= 100 || board.is_insufficient_material() {
        return false;
    }
    let moves = board.legal_moves();
    !moves.is_empty() && moves.iter().all(|&chess_move| wins_within(&played(board, chess_move), plies - 1))
}

fn wins_within(board: &Chess, plies: u32) -> bool {
    if plies == 0 || board.halfmoves() >= 100 || board.is_insufficient_material() {
        return false;
    }
    board.legal_moves().iter().any(|&chess_move| loses_within(&played(board, chess_move), plies - 1))
}

fn played(board: &Chess, chess_move: Move) -> Chess {
    let mut next = board.clone();
    next.play_unchecked(chess_move);
    next
}

const MATES_CHECKED: u32 = 4;

//the proofs of mates within MATES_CHECKED plies, each checked by playing the position out; returns how many
fn check_mates(tree: &Tree) -> usize {
    let (mut seen, mut order, mut checked) = (vec![false; tree.nodes.len()], vec![(tree.root_index(), tree.board.clone())], 0);
    seen[tree.root_index()] = true;
    while let Some((id, board)) = order.pop() {
        if let Some(proof) = tree.nodes[id].proof.filter(|proof| proof.outcome != Outcome::Draw && proof.plies <= MATES_CHECKED) {
            let forced = if proof.outcome == Outcome::Win { loses_within(&board, proof.plies) } else { wins_within(&board, proof.plies) };
            assert!(forced, "a proof of {:?} in {} plies at {}", proof.outcome, proof.plies, Fen::from_position(&board, EnPassantMode::Legal));
            checked += 1;
        }
        for (place, link) in tree.linked(id) {
            let child = tree.link_child(link) as usize;
            if !std::mem::replace(&mut seen[child], true) {
                let chess_move = tree.chess_move(tree.nodes[id].edges().start + place).to_move(&board);
                order.push((child, played(&board, chess_move)));
            }
        }
    }
    checked
}

//the mate in two with the fifty-move count at which it still fits, and at which it does not
const MATE_IN_TWO_AT_97: &str = "k7/8/2K5/8/8/8/8/7R w - - 97 80";
const MATE_IN_TWO_AT_98: &str = "k7/8/2K5/8/8/8/8/7R w - - 98 80";

#[test]
fn the_proofs_in_a_graph_are_mates() {
    let (mut checked, mut lost) = (0, 0);
    let settings = graph_settings(true);
    for fen in [MATE_IN_TWO, MATE_IN_TWO_AT_97, MATE_IN_TWO_AT_98, CORNERED_KING, KING_AND_ROOK, ROOKS] {
        let mut old = tree_for(fen, &[], &settings);
        search(&mut old, 3_000, usize::MAX, &settings, None, &mut Network::new());
        let new = shared_tree_as_tree(fen, &[], &settings);
        shared_in_flight(&new, 3_000, 2, &settings, None, &SharedNetwork::new(), usize::MAX);
        checked += check_mates(&old) + check_mates(&new.to_tree());
        lost += lost_moves(&old);
    }
    assert!(checked > 60 && lost > 0, "{checked} mates checked, {lost} moves that hold their node as lost");
}

#[test]
fn a_root_has_one_move_left_once_the_others_are_proven_lost() {
    let proof = |outcome| Proof { outcome, value: 0.0, plies: 1 };
    //the start position's twenty moves: the first `lost` are proven losses, the next `drawn` proven draws, the rest have no node
    for (lost, drawn, left) in [(0, 0, false), (18, 0, false), (19, 0, true), (20, 0, true), (18, 1, false), (19, 1, true), (0, 20, false)] {
        let mut tree = tree_after(START, &[]);
        let moves = tree.board.legal_moves();
        assert!(!tree.one_move_left(), "a root without moves");
        tree.expand(0, &moves, &vec![1.0 / moves.len() as f32; moves.len()]);
        for (index, edge) in tree.nodes[0].edges().enumerate().take(lost + drawn) {
            let mut board = tree.board.clone();
            board.play_unchecked(tree.chess_move(edge).to_move(&board));
            let (node, _) = tree.child_node(0, edge, NO_LINK, &board, false);
            tree.nodes[node].proof = Some(proof(if index < lost { Outcome::Loss } else { Outcome::Draw }));
        }
        let shared = SharedTree::from_tree(&tree);
        assert_eq!((tree.one_move_left(), shared.one_move_left()), (left, left), "{lost} lost, {drawn} drawn");
    }
}

//whatever the threads' order was: once the search is over the graph is whole (check_graph) and every node's sum is its own
//visits' scores and its moves' visits at the means they hold, but for rounding. A draw of 0.35 tells a repeat's score from the
//other side's. The trees' solid nodes give their moves the nodes their positions have: some moves hold a visited node before
//their own first visit
#[test]
fn searches_with_transpositions_on_many_threads_keep_every_nodes_sum() {
    let (mut shared, mut known) = (0, 0);
    search_each_position_on_threads(SearchSettings { draw: 0.35, ..graph_settings(false) }, |tree, settings| {
        shared += check_after_search(tree, settings, false);
        let tree = tree.to_tree();
        check_mates(&tree);
        known += known_before_visited(&tree);
    });
    assert!(shared > 0 && known > 0, "{shared} nodes shared by two moves, {known} moves given their position's node");
}

//the moves that a node's passes gave their position's node, that have had no visit of their own yet, and that stand behind a
//move without a node of the head or of the tail, where a solid node's scan does not come: it looks at them apart
fn known_before_visited(tree: &Tree) -> usize {
    let behind = |id: usize| {
        let (edges, with_node) = (tree.nodes[id].edges(), tree.linked(id).map(|(place, _)| place).collect::<Vec<_>>());
        let heads = edges.len().min(HEAD_MOVES);
        let first_without = |mut places: Range<usize>| places.find(|place| !with_node.contains(place)).unwrap_or(usize::MAX);
        let (head_stop, tail_stop) = (first_without(0..heads), first_without(heads..edges.len()));
        let known = |link: u32| tree.own_visits(link) == 0 && tree.nodes[tree.link_child(link) as usize].visit_count > 0;
        let stop = |place: usize| if place < heads { head_stop } else { tail_stop };
        tree.linked(id).filter(|&(place, link)| known(link) && place > stop(place)).count()
    };
    (0..tree.nodes.len()).filter(|&id| tree.nodes[id].known_passes > 0).map(behind).sum()
}

//a node proven while a leaf below it waits for the network counts the leaf's visit as its move's: its sum is then its visits at
//the proven score written whole, as Tree's, whatever rounding the sum had gathered. A draw of 0.35, whose multiples are not exact
#[test]
fn a_graphs_proven_node_takes_its_moves_visit_as_tree_does() {
    let settings = SearchSettings { draw: 0.35, ..graph_settings(true) };
    let (mut old, mut network) = (graph_tree_after(START, OPENING), Network::new());
    search_in_flight(&mut old, 2_000, 1, &settings, &mut network, gather_with(&settings, None));
    let (new, new_network) = (graph_shared_tree_after(START, OPENING), SharedNetwork::new());
    shared_in_flight(&new, 2_000, 1, &settings, None, &new_network, usize::MAX);
    //one more leaf, left waiting
    let round = Round { id: 1 << 40, leaves: 1, simulations: 1_000, collisions: 0, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let (mut old_boards, mut new_boards) = (Vec::new(), Vec::new());
    assert_eq!(old.gather(&round, &settings, None, Some(&network.cache), &mut old_boards), 1);
    let leaves = new.gather(&round, &settings, None, Some(&new_network.cache), &mut new_boards);
    assert_eq!(old_boards, new_boards);
    let path = leaves[0].path.clone();
    new.queue(round.id, leaves);
    assert!(path.len() >= 3, "a leaf two moves below the root at least");
    //the node below the root proven a draw, its sum its visits at the draw's score and a rounding's worth more
    let (proven, proof) = (path[1], Proof { outcome: Outcome::Draw, value: 1.0 - settings.draw, plies: 0 });
    let (visits, in_flight) = new.node(proven).counts();
    let sum = f64::from(visits) * proof.value + 1e-9;
    (old.nodes[proven].proof, old.nodes[proven].value_sum) = (Some(proof), sum);
    new.node(proven).set_proof(proof);
    new.node(proven).set_counts(visits, in_flight, sum);
    finish_leaves(&mut old, round.id, &old_boards, &settings, &mut network);
    finish_round(&new, round.id, &new_boards, &settings, &new_network);
    assert_eq!(old.nodes[proven].value_sum, f64::from(visits + 1) * proof.value, "Tree's sum of a proven node");
    assert_same_trees(&old, &new.to_tree());
}

//with transpositions a path's repeats may visit a node before it has moves, and past the visits of a solid node: its list, begun
//at its evaluation, is made solid then, as Tree::make_solid_once_visited does (the kings' walks repeat many positions)
#[test]
fn a_graphs_node_visited_before_it_had_moves_is_made_solid_once_it_has() {
    let (settings, network) = (graph_settings(false), SharedNetwork::new());
    let start = tree_after(LOCKED_PAWNS, &[]);
    let tree = SharedTree::new(start.board, start.keys).with_solid_links(8, 1).with_transpositions(true);
    shared_in_flight(&tree, 6_000, 1, &settings, None, &network, usize::MAX);
    //a call that has no visits left to make: it makes the queued lists solid and descends nothing
    assert!(tree.gather(&one_round(0), &settings, None, Some(&network.cache), &mut Vec::new()).is_empty());
    let (lists, solids) = tree.lists_and_solids();
    assert!(lists > 0 && solids > 0, "{lists} lists, {solids} solid");
    assert_eq!(tree.lists_with_a_solid_nodes_visits(), 0, "nodes with moves and a solid node's visits that kept their lists");
}

fn reachable(tree: &Tree, from: usize) -> usize {
    let mut seen = vec![false; tree.nodes.len()];
    let mut order = vec![from];
    seen[from] = true;
    while let Some(id) = order.pop() {
        for (_, link) in tree.linked(id) {
            let child = tree.link_child(link) as usize;
            if !std::mem::replace(&mut seen[child], true) {
                order.push(child);
            }
        }
    }
    seen.iter().filter(|&&seen| seen).count()
}

fn line_after(tree: &Tree, line: &[PackedMove]) -> Vec<usize> {
    let mut node = tree.root_index();
    line.iter()
        .map(|&played| {
            let edge = tree.nodes[node].edges().find(|&edge| tree.chess_move(edge) == played).expect("the line's move");
            node = tree.child_index(node, edge).expect("the line's node");
            edge
        })
        .collect()
}

#[test]
fn reusing_a_tree_with_transpositions_keeps_it_whole() {
    let tables = tables();
    let mut lines = 0;
    for (fen, moves, simulations, certainty, tables) in cases(&tables) {
        let settings = graph_settings(certainty);
        let mut tree = graph_tree_after(fen, moves);
        search(&mut tree, simulations, usize::MAX, &settings, tables, &mut Network::new());
        for line in reusable_lines(&tree) {
            let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
            let new_root = line_end(&tree, &line);
            let (visits, value_sum) = (tree.nodes[new_root].visit_count, tree.nodes[new_root].value_sum);
            let mut at_once = copied(&tree);
            at_once.play_line(&line);
            at_once.drop_stale_leaves(&settings, tables);
            check_graph(&at_once);
            assert_eq!((at_once.root().visit_count, at_once.root().value_sum.to_bits()), (visits, value_sum.to_bits()));
            assert_eq!(at_once.nodes.len(), reachable(&tree, new_root), "a node copied twice or one left out");

            let mut advanced = copied(&tree);
            advanced.move_root(&line[..1]);
            let never = AtomicBool::new(false);
            let candidates = advanced.stale_candidates(4, &never).expect("not stopped");
            assert!(candidates.is_empty(), "candidates with transpositions");
            advanced.compact(4, Some(&never));
            let rest = line_after(&advanced, &line_moves[1..]);
            advanced.move_root(&rest);
            advanced.drop_stale_candidates(&[], &candidates, &settings, tables);
            advanced.compact(1, None);
            assert_same_trees(&at_once, &advanced);
            lines += 1;
        }
    }
    assert!(lines >= 15, "{lines} lines");
}

//the edges of the uci moves down from the root, through nodes the tree has
fn edges_of_uci(tree: &Tree, line: &[&str]) -> Vec<usize> {
    let (mut board, mut node) = (tree.board.clone(), tree.root_index());
    line.iter()
        .map(|uci| {
            let played = uci.parse::<UciMove>().expect("a uci move").to_move(&board).expect("a legal move");
            let edge = tree.nodes[node].edges().find(|&edge| tree.chess_move(edge).to_move(&board) == played).expect("a move of the node");
            board.play_unchecked(played);
            node = tree.child_index(node, edge).expect("the line's node");
            edge
        })
        .collect()
}

//every move the same prior, and White a little better: 0.53 for White to move, 0.47 for Black
fn finish_leaves_evenly(tree: &mut Tree, id: u64, boards: &[u8], settings: &SearchSettings, network: &mut Network) {
    for _ in boards.as_chunks::<TOKENS_PER_BOARD>().0 {
        let (moves, turn) = tree.round_moves(id).next().expect("a waiting leaf");
        let (logits, value) = (vec![0.0; moves.len()], if turn == Color::White { 0.53 } else { 0.47 });
        tree.finish_leaf_in_order(id, logits.into_iter(), value, Some(&mut network.cache), settings);
    }
}

const SHUFFLE: [&str; 6] = ["e1d1", "e8d8", "d1e1", "d8e8", "e1d1", "e8d8"];

fn node_of(tree: &Tree, entry: u64) -> Option<&Node> {
    let graph = tree.graph.as_ref().expect("a tree with transpositions");
    graph.table.get(&entry).map(|&node| &tree.nodes[node as usize])
}

//the tree after SHUFFLE's first pair of moves, searched until the position that the game makes a third time has a node with
//moves, and that node's entry in the table
fn searched_to_the_third_time(settings: &SearchSettings) -> (Tree, u64) {
    let mut tree = graph_tree_after(LOCKED_PAWNS, &SHUFFLE[..2]);
    let third_time = graph_key(tree.keys[0], 8);
    let has_moves = |tree: &Tree| node_of(tree, third_time).is_some_and(Node::has_edges);
    let mut simulations = 0;
    while !has_moves(&tree) && simulations < 400_000 {
        simulations += 20_000;
        search_with(finish_leaves_evenly, &mut tree, simulations, usize::MAX, settings, None, &mut Network::new());
    }
    assert!(has_moves(&tree), "the first search never gave the position moves");
    (tree, third_time)
}

//a move that holds its node as a proven loss is never picked again, so it would not learn that the game has since made the node a
//draw: under the new root the moves to the node hold no loss any more, in both trees
#[test]
fn a_move_forgets_a_proven_loss_once_the_game_has_made_its_node_a_draw() {
    let settings = graph_settings(true);
    let (mut tree, third_time) = searched_to_the_third_time(&settings);
    let moves_to = |tree: &Tree| -> Vec<u32> {
        let node = tree.graph.as_ref().expect("a tree with transpositions").table[&third_time];
        let links = (0..tree.nodes.len()).flat_map(|parent| tree.linked(parent).map(|(_, link)| link));
        links.filter(|&link| tree.link_child(link) == node).collect()
    };
    //as if a descent had proven the node a loss for the side that moves into it, and its moves had learnt so
    let node = tree.graph.as_ref().expect("a tree with transpositions").table[&third_time] as usize;
    tree.nodes[node].proof = Some(Proof { outcome: Outcome::Loss, value: 0.0, plies: 3 });
    for link in moves_to(&tree) {
        tree.slot_mut(link).lost = true;
    }
    let line = edges_of_uci(&tree, &SHUFFLE[2..4]);
    let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
    let mut shared = SharedTree::from_tree(&tree);
    shared.move_root(&edges_of(&shared, &line_moves));
    shared.drop_stale_leaves(&settings, None);
    tree.play_line(&line);
    tree.drop_stale_leaves(&settings, None);
    let proven = node_of(&tree, third_time).is_some_and(|node| matches!(node.proof, Some(Proof { outcome: Outcome::Draw, .. })));
    let (kept, lost): (Vec<u32>, usize) = (moves_to(&tree), lost_moves(&tree));
    assert!(proven && !kept.is_empty(), "the node is a proven draw under the new root, with {} moves to it", kept.len());
    assert!(kept.iter().all(|&link| !tree.slot(link).lost) && lost == 0, "{lost} moves still hold a loss");
    assert_moved_as_compacted(&tree, shared);
}

//the kings step e1-d1-e1 and e8-d8-e8 twice: the position after the fourth pair of moves is the game's third. The search two pairs
//before comes to that position by other king moves, six plies down, when the game had had it once: no draw then, so it is given
//moves. The node is kept, and a search that went on through it would take the move to it for more than a draw. A SharedTree's
//reuse leaves the Tree's tree
#[test]
fn a_kept_node_is_a_draw_once_the_game_has_made_its_position_a_third_time() {
    let settings = graph_settings(true);
    let shuffle = SHUFFLE;
    let (mut tree, third_time) = searched_to_the_third_time(&settings);
    for pair in [&shuffle[2..4], &shuffle[4..]] {
        let line = edges_of_uci(&tree, pair);
        let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
        let mut shared = SharedTree::from_tree(&tree);
        shared.move_root(&edges_of(&shared, &line_moves));
        shared.drop_stale_leaves(&settings, None);
        tree.play_line(&line);
        tree.drop_stale_leaves(&settings, None);
        assert_moved_as_compacted(&tree, shared);
        let proven = node_of(&tree, third_time).is_some_and(|node| matches!(node.proof, Some(Proof { outcome: Outcome::Draw, .. })));
        assert!(proven, "the game's third time is no proven draw under the new root");
        let visits = tree.root().visit_count;
        search_with(finish_leaves_evenly, &mut tree, visits + 20_000, usize::MAX, &settings, None, &mut Network::new());
    }
    let mut fresh = graph_tree_after(LOCKED_PAWNS, &shuffle);
    search_with(finish_leaves_evenly, &mut fresh, 20_000, usize::MAX, &settings, None, &mut Network::new());
    //White's score after the king's step back, which lets Black make the third time
    let score_after_the_step = |tree: &Tree| {
        let step = edges_of_uci(tree, &["d1e1"])[0];
        tree.child(tree.root_index(), step).expect("the step's node").mean_score()
    };
    let (kept, fresh) = (score_after_the_step(&tree), score_after_the_step(&fresh));
    assert!((kept - fresh).abs() < 0.02, "the step back scores {kept:.3} in the kept tree, {fresh:.3} in a fresh one");
}

//the root's most visited move, if the node it leads to has moves to search on
fn best_edge(tree: &SharedTree) -> Option<usize> {
    let edge = *tree.principal_variation().first()?;
    tree.child(tree.root(), edge).filter(|child| child.has_edges()).map(|_| edge)
}

//a search over: the sweepers leave, and the tree is its owner's again, open for the next
fn owned_again(tree: Arc<SharedTree>) -> SharedTree {
    tree.quiet(|| tree.close());
    tree.join_sweepers();
    let mut tree = Arc::into_inner(tree).expect("no one else holds the tree");
    tree.reopen();
    tree
}

//the visits of the nodes that moves of the reachable tree do not account for: a node's visits come with its moves', but those of
//a node a dead node's move led to are in its numbers and not in any move that is left
fn visits_without_a_move(tree: &Tree) -> usize {
    let mut by_moves = vec![0u32; tree.nodes.len()];
    for id in 0..tree.nodes.len() {
        for (_, link) in tree.linked(id) {
            by_moves[tree.link_child(link) as usize] += tree.move_visits(link);
        }
    }
    (1..tree.nodes.len()).filter(|&id| tree.nodes[id].visit_count > by_moves[id]).count()
}

#[test]
fn continuing_a_reused_tree_searches_as_a_compacted_one_does() {
    let tables = tables();
    let mut continued = 0;
    for transpositions in [false, true] {
        for (fen, moves, simulations, certainty, tables) in cases(&tables).into_iter().take(4) {
            let settings = SearchSettings { transpositions, ..settings(certainty) };
            let mut tree = tree_for(fen, moves, &settings);
            search(&mut tree, simulations, usize::MAX, &settings, tables, &mut Network::new());
            for line in reusable_lines(&tree).into_iter().take(2) {
                let line_moves: Vec<PackedMove> = line.iter().map(|&edge| tree.chess_move(edge)).collect();
                let mut old = copied(&tree);
                old.play_line(&line);
                old.drop_stale_leaves(&settings, tables);
                search(&mut old, simulations + 3_000, usize::MAX, &settings, tables, &mut Network::new());
                old.compact(1, None);

                let mut shared = shared_tree_as_tree(fen, moves, &settings);
                shared_in_flight(&shared, simulations, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
                shared.move_root(&edges_of(&shared, &line_moves));
                shared.drop_stale_leaves(&settings, tables);
                shared.drain();
                shared_in_flight(&shared, simulations + 3_000, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
                assert_same_trees(&old, &shared.to_reachable_tree());
                shared.move_root(&[]);
                shared.drain();
                check_drained(&shared);
                continued += 1;
            }
        }
    }
    assert!(continued >= 16, "{continued} continued searches");
}

#[test]
fn a_dead_node_is_revived_by_a_transposition_before_the_sweep() {
    let tables = tables();
    let (mut revived_trees, mut lazy_visits, mut strict_visits) = (0, 0, 0);
    for (fen, moves, simulations, certainty, tables) in cases(&tables).into_iter().take(4) {
        let settings = graph_settings(certainty);
        let built = || {
            let tree = graph_shared_tree_after(fen, moves);
            shared_in_flight(&tree, simulations, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
            tree
        };
        let lines: Vec<Vec<PackedMove>> = {
            let tree = built().to_tree();
            reusable_lines(&tree).into_iter().take(2).map(|line| line.iter().map(|&edge| tree.chess_move(edge)).collect()).collect()
        };
        for line in lines {
            //the same search twice: the dead rest of the tree freed at once, and not at all before the search goes on
            let mut strict = built();
            strict.move_root(&edges_of(&strict, &line));
            strict.drain();
            shared_in_flight(&strict, simulations + 2_000, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
            let strict_tree = strict.to_reachable_tree();
            check_graph(&strict_tree);
            strict.move_root(&[]);
            strict.drain();
            check_drained(&strict);

            //halfway, the first dead nodes freed: their children have no references left, and their table entries are made over
            for freed in [0, 1, 40] {
                let mut lazy = built();
                lazy.move_root(&edges_of(&lazy, &line));
                lazy.reclaim(freed);
                shared_in_flight(&lazy, simulations + 2_000, 1, &settings, tables, &SharedNetwork::new(), usize::MAX);
                lazy.check_refs();
                let lazy_tree = lazy.to_reachable_tree();
                check_graph(&lazy_tree);
                lazy.move_root(&[]);
                lazy.drain();
                assert_same_trees(&lazy_tree, &lazy.to_reachable_tree());
                check_drained(&lazy);
                if freed == 0 {
                    lazy_visits += visits_without_a_move(&lazy_tree);
                    strict_visits += visits_without_a_move(&strict_tree);
                    revived_trees += usize::from(!trees_alike(&lazy_tree, &strict_tree));
                }
            }
        }
    }
    assert!(revived_trees > 0, "no dead node was revived");
    assert!(lazy_visits > strict_visits, "{lazy_visits} nodes carry old visits against {strict_visits} in a tree made afresh");
}

//whether two trees have the same nodes' numbers, whatever the order
fn trees_alike(one: &Tree, other: &Tree) -> bool {
    let numbers = |tree: &Tree| -> Vec<(u32, u64)> {
        let mut numbers: Vec<_> = tree.nodes.iter().map(|node| (node.visit_count, node.value_sum.to_bits())).collect();
        numbers.sort_unstable();
        numbers
    };
    numbers(one) == numbers(other)
}

//for a graph no thread works in: every node's sum is its own visits' scores and its moves' visits at the means they hold
//(assert_move_means), and a proven node's its visits at its proven score. `root_too` as assert_move_means_of's
fn check_move_means(tree: &Tree, settings: &SearchSettings, root_too: bool) {
    assert_move_means_of(tree, settings, root_too);
    for node in &tree.nodes {
        if let Some(proof) = node.proof {
            assert_close(node.value_sum, f64::from(node.visit_count) * proof.value, node.visit_count, "a proven node's sum");
        }
    }
}

//the checks of a tree no thread works in, whatever garbage it holds; returns the nodes that several moves lead to.
//`root_was_proven`: the root had a proof before the game came to it, which leaves its sum another than its moves' (a graph's)
fn check_after_search(tree: &SharedTree, settings: &SearchSettings, root_was_proven: bool) -> usize {
    //what a hardware check asks of a real search's tree (Searches.audit), which holds of the tests' trees too
    tree.audit();
    if settings.transpositions {
        let reachable = tree.to_reachable_tree();
        check_move_means(&reachable, settings, !root_was_proven);
        return check_graph(&reachable);
    }
    if !settings.certainty {
        check_reused_tree(tree, settings);
    }
    0
}

//whether the move's node is proven: the game then comes to a root whose proof is dropped
fn leads_to_a_proven_node(tree: &SharedTree, edge: usize) -> bool {
    tree.child(tree.root(), edge).is_some_and(|child| child.proof().is_some())
}

#[test]
fn gc_workers_beside_searching_threads_lose_no_live_node() {
    let network = SharedNetwork::new();
    let (mut reclaimed, mut shared_nodes) = (0, 0);
    for transpositions in [false, true] {
        for certainty in [false, true] {
            let settings = SearchSettings { transpositions, ..settings(certainty) };
            for threads in [2, 8, 24] {
                let mut tree = shared_tree_for(START, OPENING, &settings);
                let mut root_was_proven = false;
                for _ in 0..8 {
                    let searching = Arc::new(tree);
                    searching.start_sweepers(2);
                    let target = searching.root().visits() + 1_500;
                    search_on_threads(&searching, threads, target, 2, 16, &settings, &network, usize::MAX);
                    tree = owned_again(searching);
                    shared_nodes += check_after_search(&tree, &settings, root_was_proven);
                    reclaimed += tree.counts.reclaimed.load(Ordering::Relaxed);
                    let Some(edge) = best_edge(&tree) else { break };
                    root_was_proven = leads_to_a_proven_node(&tree, edge);
                    tree.move_root(&[edge]);
                    //a repeat or a game's end of the old root's game may be neither from the new root's
                    tree.drop_stale_leaves(&settings, None);
                }
                //whatever the sweepers left is freed at the end
                tree.drain();
                check_drained(&tree);
            }
        }
    }
    assert!(reclaimed > 0 && shared_nodes > 0, "{reclaimed} nodes freed, {shared_nodes} shared");
}

#[test]
fn lost_races_free_their_references() {
    let network = SharedNetwork::new();
    for transpositions in [false, true] {
        let settings = SearchSettings { transpositions, ..settings(true) };
        let mut orphans = 0;
        for _ in 0..6 {
            let mut tree = shared_tree_after(START, &[]).with_transpositions(transpositions);
            search_on_threads(&tree, 24, 3_000, 3, 16, &settings, &network, usize::MAX);
            orphans += tree.counts.orphans.load(Ordering::Relaxed);
            //the node and the link a thread that lost made are in the pools again, and every reference is one of the moves'
            tree.check_refs();
            tree.move_root(&[]);
            tree.drain();
            check_drained(&tree);
        }
        assert!(orphans > 0, "no thread lost a race, transpositions {transpositions}");
    }
}

//a game of `moves` moves of the engine's kind: a search, the most visited move played, again. The searches end at `visits` at the
//root, or only when the memory is full. With `compact`, a moved tree whose arenas give out freed room is compacted, as Searches does.
//Returns the tree's last owner and the compactions
fn play_a_game(
    moves: usize,
    visits: Option<u32>,
    limit: usize,
    sweepers: usize,
    check_footprint: bool,
    compact: bool,
) -> (SharedTree, usize) {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let fresh_visits = {
        let tree = shared_tree_after(START, OPENING);
        shared_in_flight(&tree, visits.unwrap_or(u32::MAX >> 1), 2, &settings, None, &network, limit);
        tree.root().visits()
    };
    let mut tree = shared_tree_after(START, OPENING);
    let (mut restarts, mut played, mut compactions) = (0, 0, 0);
    while played < moves {
        let searching = Arc::new(tree);
        searching.start_sweepers(sweepers);
        //the room is looked at between steps of the search, which ends with a root that is decided as well: a mate found has no end
        while !searching.is_full() && !searching.root_decided() && visits.is_none_or(|visits| searching.root().visits() < visits) {
            let target = searching.root().visits() + 50;
            shared_in_flight(&searching, visits.map_or(target, |visits| target.min(visits)), 2, &settings, None, &network, limit);
            assert!(searching.allocated_bytes() <= limit, "{} bytes of {limit}", searching.allocated_bytes());
        }
        assert!(!searching.has_garbage() || !searching.is_full(), "a search ended full with garbage left");
        let reached = f64::from(searching.root().visits());
        let decided = searching.root_decided();
        assert!(
            decided || reached >= 0.8 * f64::from(fresh_visits),
            "move {played}: {reached} visits against a fresh tree's {fresh_visits}"
        );
        tree = owned_again(searching);
        assert!(
            !check_footprint || played < 20 || !tree.sprawls(limit),
            "move {played}: {} bytes of arenas for a limit of {limit}; (arena, in use) of nodes, edges, links and slots: {:?}",
            tree.footprint_bytes(),
            tree.arena_bytes()
        );
        match best_edge(&tree) {
            Some(edge) => tree.move_root(&[edge]),
            None => {
                tree = shared_tree_after(START, OPENING);
                restarts += 1;
            }
        }
        if compact && tree.gives_out_freed_room(limit) {
            let compacted = tree.compact(4, None, usize::MAX).expect("a compaction without a time");
            check_drained(&compacted);
            assert!(
                !compacted.gives_out_freed_room(limit),
                "a compacted tree of {} bytes for a limit of {limit}",
                compacted.footprint_bytes()
            );
            (tree, compactions) = (compacted, compactions + 1);
        }
        played += 1;
    }
    assert!(restarts <= 3, "{restarts} games ended");
    (tree, compactions)
}

fn one_trees_bytes(visits: u32) -> usize {
    let tree = shared_tree_after(START, OPENING);
    shared_in_flight(&tree, visits, 2, &settings(true), None, &SharedNetwork::new(), usize::MAX);
    tree.allocated_bytes()
}

//the memory is more than a move's tree and the last move's dead rest: descents seldom free any, and the arenas stay near the limit
#[test]
fn a_game_stays_within_the_memory_limit() {
    let limit = one_trees_bytes(800) * 5 / 2;
    for sweepers in [0, 2] {
        play_a_game(200, Some(800), limit, sweepers, true, false);
    }
}

//the memory is full at every move and the last move's dead rest is more than the room left: the descents or the sweepers free
//it as the search needs it, and the freed room is used again
#[test]
fn a_game_that_fills_the_memory_every_move_keeps_to_the_limit() {
    let limit = one_trees_bytes(800) * 8 / 5;
    let (tree, _) = play_a_game(120, None, limit, 0, false, false);
    assert!(tree.counts.assists.load(Ordering::Relaxed) > 0, "no descent freed any garbage");
    //the arenas have the room freed runs of every length left, but not much more than the limit: the runs are joined
    assert!(tree.footprint_bytes() <= limit * 3 / 2, "{} bytes of arenas for a limit of {limit}: {:?}", tree.footprint_bytes(), tree.arena_bytes());
    play_a_game(120, None, limit, 2, false, false);
}

//a game whose arenas reach the limit is compacted at the moves after, and its searches go on in the copies as in any tree
#[test]
fn a_game_compacted_at_the_memory_limit_keeps_to_it() {
    let limit = one_trees_bytes(800) * 5 / 2;
    for (visits, sweepers) in [(Some(800), 2), (None, 0)] {
        let (_, compactions) = play_a_game(60, visits, limit, sweepers, true, true);
        assert!(compactions >= 5, "{compactions} compactions");
    }
}

//a tree with the engine's own making of solid lists, at SOLID_TREE_THRESHOLD visits as compacted() makes them, for the
//settings' transpositions
fn compactable_tree_after(fen: &str, moves: &[&str], settings: &SearchSettings) -> SharedTree {
    let tree = tree_after(fen, moves);
    SharedTree::new(tree.board, tree.keys).with_transpositions(settings.transpositions)
}

//a compaction on any number of threads is compacted()'s tree in the same arenas, of a graph or not, with garbage after a move or
//without; and a game goes on in the copies
#[test]
fn compacting_on_threads_makes_compacteds_tree() {
    let network = SharedNetwork::new();
    let (mut compactions, mut proven, mut shared_nodes) = (0, 0, 0);
    for transpositions in [false, true] {
        let settings = SearchSettings { transpositions, ..settings(true) };
        for (fen, moves) in [(START, OPENING), (KING_AND_ROOK, &[][..])] {
            let mut tree = compactable_tree_after(fen, moves, &settings);
            let mut root_was_proven = false;
            for turn in 0..6 {
                let searching = Arc::new(tree);
                searching.start_sweepers(1);
                let target = searching.root().visits() + 3_000;
                search_on_threads(&searching, 4, target, 2, 16, &settings, &network, usize::MAX);
                tree = owned_again(searching);
                for moved in [false, true] {
                    let expected = tree.compacted();
                    for threads in [1, 2, 5, 16] {
                        let copy = tree.compact(threads, None, usize::MAX).expect("a compaction without a time");
                        copy.assert_same_arenas(&expected);
                        check_drained(&copy);
                        //the old arenas and the copy within 3/2 of the memory limit
                        let both = tree.footprint_bytes() + copy.footprint_bytes();
                        assert!(tree.compact(threads, None, both / 2).is_none(), "a compaction past the memory limit");
                        assert!(tree.compact(threads, None, 2 * both).is_some(), "a compaction within the memory limit");
                    }
                    shared_nodes += check_after_search(&expected, &settings, root_was_proven);
                    proven += proven_nodes(&expected.to_reachable_tree());
                    compactions += 1;
                    if moved {
                        break;
                    }
                    let Some(edge) = best_edge(&tree) else { break };
                    root_was_proven = leads_to_a_proven_node(&tree, edge);
                    tree.move_root(&[edge]);
                    tree.drop_stale_leaves(&settings, None);
                }
                if turn % 2 == 1 {
                    tree = tree.compact(3, None, usize::MAX).expect("a compaction without a time");
                }
            }
        }
    }
    assert!(compactions >= 40 && proven > 0 && shared_nodes > 0, "{compactions} compactions, {proven} proven nodes, {shared_nodes} shared");
}

//a compaction whose walk says it would take much of its search's time gives way: the tree is left as it was, and searched as it is
#[test]
fn a_compaction_too_long_for_its_search_leaves_the_tree_as_it_was() {
    let network = SharedNetwork::new();
    for transpositions in [false, true] {
        let settings = SearchSettings { transpositions, ..settings(true) };
        let mut tree = compactable_tree_after(START, OPENING, &settings);
        search_on_threads(&tree, 4, 20_000, 2, 16, &settings, &network, usize::MAX);
        tree.move_root(&[best_edge(&tree).expect("a move")]);
        let expected = tree.compacted();
        for seconds in [None, Some(1e9)] {
            tree.compact(4, seconds, usize::MAX).expect("time enough").assert_same_arenas(&expected);
        }
        assert!(tree.compact(4, Some(0.0), usize::MAX).is_none(), "a compaction with no time");
        tree.check_refs();
        tree.compacted().assert_same_arenas(&expected);
        let target = tree.root().visits() + 2_000;
        search_on_threads(&tree, 4, target, 2, 16, &settings, &network, usize::MAX);
        tree.check_refs();
    }
}

#[test]
fn search_move_drain_100_times_returns_to_the_same_bytes() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let mut tree = shared_tree_after(START, OPENING);
    let (mut footprints, mut restarts) = (Vec::new(), 0);
    while footprints.len() < 100 {
        let target = tree.root().visits() + 500;
        shared_in_flight(&tree, target, 2, &settings, None, &network, usize::MAX);
        match best_edge(&tree) {
            Some(edge) => tree.move_root(&[edge]),
            None => {
                tree = shared_tree_after(START, OPENING);
                restarts += 1;
                continue;
            }
        }
        tree.drain();
        //the room in use is what the root reaches: no node, link, slot or edge is left behind by a move, a list made solid or a loss
        check_drained(&tree);
        footprints.push(tree.footprint_bytes());
    }
    assert!(restarts <= 3, "{restarts} games ended");
    let (settled, last) = (footprints[20..].iter().copied().min().expect("moves"), footprints[99]);
    assert!(last <= settled * 3, "arenas of {last} bytes against {settled} a while ago");
}

#[test]
fn a_kept_tree_is_owned_again_after_every_search() {
    let (settings, network) = (graph_settings(true), SharedNetwork::new());
    let mut tree = graph_shared_tree_after(START, OPENING);
    for _ in 0..50 {
        let searching = Arc::new(tree);
        searching.start_sweepers(2);
        let target = searching.root().visits() + 300;
        search_on_threads(&searching, 4, target, 2, 16, &settings, &network, usize::MAX);
        searching.quiet(|| searching.close());
        searching.join_sweepers();
        assert_eq!(Arc::weak_count(&searching), 0, "a sweeper still holds the tree");
        tree = Arc::into_inner(searching).expect("the last owner");
        tree.reopen();
        match best_edge(&tree) {
            Some(edge) => tree.move_root(&[edge]),
            None => tree = graph_shared_tree_after(START, OPENING),
        }
    }

    //a tree dropped with its sweepers at work: they find it gone and leave
    let searching = Arc::new(graph_shared_tree_after(START, OPENING));
    search_on_threads(&searching, 8, 20_000, 2, 16, &settings, &network, usize::MAX);
    let mut tree = owned_again(searching);
    tree.move_root(&[best_edge(&tree).expect("a move")]);
    let searching = Arc::new(tree);
    assert!(searching.has_garbage());
    searching.start_sweepers(2);
    let sweepers = searching.take_sweepers();
    assert_eq!(sweepers.len(), 2);
    drop(searching);
    let (done, left) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        sweepers.into_iter().for_each(|sweeper| sweeper.join().expect("a sweeper"));
        done.send(()).expect("the test");
    });
    left.recv_timeout(Duration::from_secs(20)).expect("the sweepers leave once the tree is gone");
}

#[test]
fn starting_on_a_reused_300k_node_tree_takes_under_20_ms() {
    let (settings, network) = (graph_settings(true), SharedNetwork::new());
    let mut tree = graph_shared_tree_after(START, OPENING);
    search_on_threads(&tree, 8, 340_000, 3, 64, &settings, &network, usize::MAX);
    let nodes = tree.in_use().nodes;
    assert!(nodes >= 300_000, "{nodes} nodes");
    let edge = best_edge(&tree).expect("a move");
    let started = Instant::now();
    let searching = Arc::new(tree);
    searching.join_sweepers();
    tree = Arc::into_inner(searching).expect("the last owner");
    tree.reopen();
    assert!(!tree.sprawls(usize::MAX));
    tree.move_root(&[edge]);
    tree.drop_stale_leaves(&settings, None);
    let searching = Arc::new(tree);
    searching.start_sweepers(2);
    let took = started.elapsed();
    assert!(took < Duration::from_millis(20), "starting took {took:?}");

    //the search goes on beside the sweepers, which leave their garbage when it ends
    let target = searching.root().visits() + 2_000;
    search_on_threads(&searching, 4, target, 2, 16, &settings, &network, usize::MAX);
    let mut tree = owned_again(searching);
    tree.check_refs();
    tree.move_root(&[]);
    tree.drain();
    check_drained(&tree);
    assert!(tree.counts.reclaimed.load(Ordering::Relaxed) > 0);
}

//the calls of a round take its leaves between them: the round's number in all and no leaf twice, their boards in their leaves' order
#[test]
fn calls_that_gather_a_round_together_take_its_leaves_between_them() {
    let network = SharedNetwork::new();
    crate::search::shared::JITTER.store(true, Ordering::Relaxed);
    for transpositions in [false, true] {
        let settings = SearchSettings { transpositions, ..settings(true) };
        let tree = shared_tree_for(START, OPENING, &settings);
        shared_in_flight(&tree, 3_000, 2, &settings, None, &network, usize::MAX);
        let mut full = 0;
        for id in 1_000..1_020 {
            //collisions enough for each call to go on until the round is full
            let round = Round { id, leaves: 48, simulations: 100_000, collisions: 10_000, visit_limit: u32::MAX, memory_limit: usize::MAX };
            let together = Together::default();
            let gather = || {
                let mut boards = Vec::new();
                let leaves = tree.gather_together(&round, &together, None, &settings, None, Some(&network.cache), &mut boards);
                (leaves, boards)
            };
            let calls: Vec<_> = std::thread::scope(|scope| {
                let calls: Vec<_> = (0..4).map(|_| scope.spawn(gather)).collect();
                calls.into_iter().map(|call| call.join().expect("a thread")).collect()
            });
            let (mut leaves, mut boards) = (Vec::new(), Vec::new());
            for (call_leaves, call_boards) in calls {
                leaves.extend(call_leaves);
                boards.extend(call_boards);
            }
            let nodes: HashSet<usize> = leaves.iter().map(|leaf| *leaf.path.last().expect("the leaf's node")).collect();
            assert!(leaves.len() <= 48 && nodes.len() == leaves.len(), "{} leaves on {} nodes", leaves.len(), nodes.len());
            assert_eq!((boards.len(), tree.pending()), (leaves.len() * TOKENS_PER_BOARD, leaves.len()));
            full += usize::from(leaves.len() == 48);
            tree.queue(id, leaves);
            finish_round(&tree, id, &boards, &settings, &network);
        }
        assert!(full >= 15, "{full} of 20 rounds had all their leaves");
        assert_eq!(tree.pending(), 0);
        check_after_search(&tree, &settings, false);
    }
}

#[test]
fn a_call_asks_for_help_once_it_has_made_its_simulations_alone() {
    let (settings, network) = (settings(true), SharedNetwork::new());
    let round = Round { id: 0, leaves: 8, simulations: 120, collisions: 8, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let asked = Cell::new(0);
    let ask = || asked.set(asked.get() + 1);
    let gathered = |tree: &SharedTree, cache: Option<&SharedCache>| {
        tree.gather_together(&round, &Together::default(), Some((40, &ask)), &settings, None, cache, &mut Vec::new()).len()
    };
    //a fresh tree's root is its one leaf: the call ends on its collisions, short of the simulations it makes alone
    assert_eq!((gathered(&shared_tree_after(START, &[]), None), asked.get()), (1, 0));
    //every answer of a tree searched before is in the cache: no leaf, and the call goes on past them
    shared_in_flight(&shared_tree_after(START, &[]), 20_000, 1, &settings, None, &network, usize::MAX);
    let again = shared_tree_after(START, &[]);
    assert_eq!((gathered(&again, Some(&network.cache)), asked.get(), again.root().visits()), (0, 1, 120));
}

//the gathering calls of many threads leave every count of descents in flight exact. With rounds out and no call in progress
//each node's and each move's count is the leaves that wait (assert_waiting_counts), and there is none once they are back:
//with and without transpositions, on 8 and 24 threads, far from a memory limit and where the search fills
//it. The calls send descents down in runs, each counted at a move in one step: a run cut short (by a result, by the round's
//or the search's end, by the room, by a leaf another call took) or a collision is where a count would be left behind
#[test]
fn many_threads_gathers_leave_the_counts_of_the_leaves_that_wait() {
    crate::search::shared::JITTER.store(true, Ordering::Relaxed);
    let (mut waited, mut filled) = (0, 0);
    for transpositions in [false, true] {
        for (fen, moves) in [(START, OPENING), (KING_AND_ROOK, &[][..])] {
            for threads in [8, 24] {
                for memory_limit in [usize::MAX, 3_000_000] {
                    let settings = SearchSettings { transpositions, ..settings(true) };
                    let (tree, network) = (shared_tree_for(fen, moves, &settings), SharedNetwork::new());
                    search_on_threads(&tree, threads, 2_000, 2, 16, &settings, &network, usize::MAX);
                    tree.assert_waiting_counts();
                    //every thread gathers rounds and leaves them out, until the search has had its visits or is full
                    let next_round = AtomicU64::new(1 << 32);
                    let most_visits = if memory_limit == usize::MAX { 12_000 } else { 1_000_000 };
                    for _ in 0..200 {
                        let out: std::sync::Mutex<Vec<(u64, Vec<u8>)>> = std::sync::Mutex::new(Vec::new());
                        std::thread::scope(|scope| {
                            for _ in 0..threads {
                                scope.spawn(|| {
                                    for leaves in [16, 64] {
                                        let id = next_round.fetch_add(1, Ordering::Relaxed);
                                        let round = Round { id, leaves, simulations: 64 * leaves, collisions: leaves, visit_limit: most_visits, memory_limit };
                                        let mut boards = Vec::new();
                                        tree.queue(id, tree.gather(&round, &settings, None, Some(&network.cache), &mut boards));
                                        out.lock().expect("the rounds out").push((id, boards));
                                    }
                                });
                            }
                        });
                        tree.assert_waiting_counts();
                        waited += tree.pending();
                        let out = out.into_inner().expect("the rounds out");
                        if out.iter().all(|(_, boards)| boards.is_empty()) {
                            break;
                        }
                        for (id, boards) in out {
                            finish_round(&tree, id, &boards, &settings, &network);
                        }
                        assert_eq!(tree.pending(), 0);
                        tree.assert_waiting_counts();
                    }
                    assert!(tree.is_full() || tree.root().visits() >= most_visits, "the search went on to its visits or its room");
                    //the limit is passed by no more than what no descent reserves: a batch of lists made solid, a slot a move
                    let unreserved = 2 * crate::search::MOST_MOVES * 16;
                    assert!(memory_limit == usize::MAX || tree.allocated_bytes() <= memory_limit + unreserved, "{} bytes", tree.allocated_bytes());
                    filled += usize::from(tree.is_full());
                    check_after_search(&tree, &settings, false);
                    if !transpositions {
                        check_tree(&tree, &settings);
                    }
                }
            }
        }
    }
    assert!(waited > 100_000 && filled >= 6, "{waited} leaves waited when the counts were recounted, {filled} searches filled their room");
}

thread_local!(static STARTS: Cell<u32> = const { Cell::new(0) });
thread_local!(static PROVEN_AT_START: Cell<usize> = const { Cell::new(usize::MAX) });

//for WRITER_AT_START: as another thread that had waited for the tree would, proves the node PROVEN_AT_START a draw where the
//call asks for its second descent, when its walk holds a run in that node and below it
fn prove_the_node_at_the_second_start(tree: &SharedTree) -> bool {
    STARTS.set(STARTS.get() + 1);
    if STARTS.get() != 2 {
        return false;
    }
    let id = PROVEN_AT_START.get();
    let (visits, in_flight) = tree.node(id).counts();
    let proof = Proof { outcome: Outcome::Draw, value: 0.5, plies: 0 };
    tree.node(id).set_proof(proof);
    tree.node(id).set_counts(visits, in_flight, f64::from(visits) * proof.value);
    true
}

//a writer that a call lets in between two descents of a run may prove a node the run is in. Single descents let a writer in
//only at the root and then stop at the proven node. A walk does the same: the descent it asked for starts at the root again,
//and none of the run's later descents takes a leaf below the node, where without that the run's did. The root has one move
//(the pawn's step that parries the queen's check), so the call's whole run goes into that move's node, which is proven where
//the call asks for its second descent. The call's counts are exact when it is over
#[test]
fn a_walk_that_lets_a_writer_in_starts_its_next_descent_at_the_root() {
    let settings = graph_settings(true);
    let (tree, network) = (graph_shared_tree_after("rnb1kbnr/pppp1ppp/8/4p3/7q/5P2/PPPPP1PP/RNBQKBNR w KQkq - 1 2", &[]), SharedNetwork::new());
    shared_in_flight(&tree, 3_000, 1, &settings, None, &network, usize::MAX);
    assert_eq!(tree.root().edges().len(), 1, "the root's one move");
    let round = Round { id: 1 << 40, leaves: 32, simulations: 2_048, collisions: 32, visit_limit: u32::MAX, memory_limit: usize::MAX };
    let proven = tree.child_index(tree.root(), tree.root().edges().start).expect("the move's node");
    (STARTS.set(0), PROVEN_AT_START.set(proven));
    crate::search::shared::WRITER_AT_START.set(Some(prove_the_node_at_the_second_start));
    let mut boards = Vec::new();
    //without the cache: every leaf waits, as with a real network, and no cached answer sends the walk back to the root
    let leaves = tree.gather(&round, &settings, None, None, &mut boards);
    crate::search::shared::WRITER_AT_START.set(None);
    assert!(STARTS.get() > 2, "{} descents asked for", STARTS.get());
    assert_eq!(leaves.len(), 1, "leaves taken below the node proven after the first descent");
    tree.queue(round.id, leaves);
    tree.assert_waiting_counts();
    finish_round(&tree, round.id, &boards, &settings, &network);
    assert_eq!(tree.pending(), 0);
    tree.assert_waiting_counts();
    check_after_search(&tree, &settings, false);
}

//one thread's gather on a shared tree leaves the tree that its single descents leave (gather_by_descents), round by round:
//in the engine's rounds (up to 64 leaves, 64 simulations a leaf, as beside a round that is out), with two and sixteen rounds
//out, with and without transpositions and proofs, the lists made solid in batches as the engine makes them.
//With one_thread_searches_as_tree_does and its kin this holds the shared tree's runs to Tree's, and both to the descents.
//It would catch a run counted at a move and not taken back, a run one descent too long, a step made at another moment
#[test]
fn one_threads_gather_on_a_shared_tree_is_its_single_descents() {
    let mut rounds = 0;
    for transpositions in [false, true] {
        for certainty in [false, true] {
            for (fen, moves) in POSITIONS {
                for in_flight in [2, 16] {
                    let settings = SearchSettings { transpositions, ..settings(certainty) };
                    let (by_descents, by_runs) = (shared_tree_for(fen, moves, &settings), shared_tree_for(fen, moves, &settings));
                    let (descents_network, runs_network) = (SharedNetwork::new(), SharedNetwork::new());
                    let mut out = VecDeque::new();
                    loop {
                        let room = by_runs.root().visits() as usize + by_runs.pending() < 5_000 && !by_runs.is_full();
                        if room && out.len() < in_flight {
                            let leaves = (by_runs.root().visits() / 16).clamp(1, 64);
                            let round = Round { id: rounds, leaves, simulations: 64 * leaves, collisions: leaves, visit_limit: 5_000, memory_limit: usize::MAX };
                            let (mut descents_boards, mut runs_boards) = (Vec::new(), Vec::new());
                            by_descents.queue(rounds, by_descents.gather_by_descents(&round, &settings, None, Some(&descents_network.cache), &mut descents_boards));
                            by_runs.queue(rounds, by_runs.gather(&round, &settings, None, Some(&runs_network.cache), &mut runs_boards));
                            let what = format!("{fen}, transpositions {transpositions}, {in_flight} rounds out, round {rounds}");
                            assert!(runs_boards == descents_boards, "{what}: the leaves' boards");
                            //the whole trees at every eighth round, which keeps the test to a few seconds
                            if rounds % 8 == 0 {
                                assert_same_trees(&by_descents.to_tree(), &by_runs.to_tree());
                                by_runs.assert_waiting_counts();
                            }
                            out.push_back((rounds, runs_boards));
                            rounds += 1;
                            continue;
                        }
                        let Some((id, boards)) = out.pop_front() else { break };
                        finish_round(&by_descents, id, &boards, &settings, &descents_network);
                        finish_round(&by_runs, id, &boards, &settings, &runs_network);
                    }
                    assert_same_trees(&by_descents.to_tree(), &by_runs.to_tree());
                    by_runs.assert_waiting_counts();
                }
            }
        }
    }
    assert!(rounds > 5_000, "{rounds} rounds compared");
}
