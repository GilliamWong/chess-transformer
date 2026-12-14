//mcts.py's search operation for operation: a round of one leaf is exactly mcts.py's
use crate::rules::{
    FIFTY_MOVE_PLIES, MoveIds, PackedMove, Tables, encode_board, game_result, one_short_of_threefold, position_identity,
    position_key, sort_moves_in_python_order,
};
use rand_chacha::ChaCha8Rng;
use rand_distr::{Distribution, Gamma};
use shakmaty::{Chess, Color, Move, MoveList, Position};
use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::mem::MaybeUninit;
use std::ops::Range;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

#[derive(Clone, Copy)]
pub struct SearchSettings {
    pub c_puct: f64,
    pub c_puct_factor: f64,
    pub c_puct_base: f64,
    pub fpu_reduction: f64,
    pub draw: f64,
    pub value_sharpness: f64, //1 is mcts.py's search
    //proven results end descents; mcts.py has none
    pub certainty: bool,
    //one node a position; mcts.py has none. A move then keeps its node's mean, taken whenever a descent passes it, and its
    //node's parent the sum of those; a visit goes on through a node other paths made (lc0's dag search)
    pub transpositions: bool,
}

//a proven result, for the side that played into the node
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Outcome {
    Loss,
    Draw,
    Win,
}

#[derive(Clone, Copy)]
pub struct Proof {
    pub outcome: Outcome,
    pub value: f64, //the node's score under the proof
    pub plies: u32, //to the game's end
}

//plies a tablebase win or loss counts, so that a mate comes first
const TABLEBASE_PLIES: u32 = 1000;

fn proof_rank(proof: &Proof) -> (Outcome, i64) {
    let plies = i64::from(proof.plies);
    (proof.outcome, match proof.outcome {
        Outcome::Win => -plies,
        Outcome::Draw => 0,
        Outcome::Loss => plies,
    })
}

#[derive(Clone, Copy)]
#[repr(align(64))]
pub struct Node {
    pub visit_count: u32,
    //simulations waiting for the network through this node, and a gathering round's collisions; with transpositions only those
    //that wait at it, its moves counting those that wait through them (Tree::in_flight_nodes)
    in_flight: u32,
    pub value_sum: f64,
    visited_policy_sqrt: f64, //sqrt of the sum of visited children's priors
    //first edge above the low 8 bits, number of edges in them (at most 218); 0 until expanded
    edges_at: u64,
    pub proof: Option<Proof>, //only with SearchSettings' certainty, and never at the root
    children: u32,            //its moves with a node (NO_LINK)
    //with transpositions: the passes made that gave its moves the nodes their positions already had (Tree::link_known_moves)
    known_passes: u8,
    //one past the last of its moves that was given one, 0 if none was: a solid node's selection looks that far for moves with a node
    known_to: u8,
}

const NO_NODE: u32 = u32::MAX;

//a move with a node has a link in its node's list, or a slot once the node has SOLID_TREE_THRESHOLD visits. A move is named by its
//link, or by SOLID with its slot; a node's children is NO_LINK, its first link or SOLID with its first slot. Link 0 is never given out
pub const NO_LINK: u32 = 0;
pub const SOLID: u32 = 1 << 31;
pub const SOLID_TREE_THRESHOLD: u32 = 100;
//the visits at which a node's first pass of link_known_moves is due, whether its moves with a node are a list or slots: below
//SOLID_TREE_THRESHOLD, so that the nodes of a few dozen visits have theirs
pub const KNOWN_FIRST_VISITS: u32 = 32;
//the passes of link_known_moves a node may have: each after the first is due at four times the visits the one before was due
//at, and the last of them at KNOWN_FIRST_VISITS << 24, within the u32 of a node's visits
pub const KNOWN_PASSES: u32 = 13;

//the visits at which a node that has had `passes` passes is due the next; `passes` below KNOWN_PASSES
pub fn known_pass_due_at(passes: u32) -> u64 {
    u64::from(KNOWN_FIRST_VISITS) << (2 * passes)
}

//the passes due to a node of `visits` visits
pub fn known_passes_due(visits: u32) -> u32 {
    (0..KNOWN_PASSES).take_while(|&passes| u64::from(visits) >= known_pass_due_at(passes)).count() as u32
}

pub fn listed(link: u32) -> bool {
    link & SOLID == 0
}

//the mean of a move that holds none yet
pub const NO_MEAN: f32 = -1.0;

//a move's node and, with transpositions, what the move holds of its own: selection weighs the node's moves by these alone and
//reads no move's node (Tree::move_value). Without transpositions only `child` is used, and selection reads the nodes
#[derive(Clone, Copy)]
pub struct Slot {
    child: u32,
    //the move's own visits: its node counts every path's
    visits: u32,
    //its node's mean_score when the move was given the node (link_known_moves), or a descent last passed the move or a backup
    //went through it; NO_MEAN until then
    mean: f32,
    //the descents through the move whose leaves wait for the network, and a gathering round's collisions
    pending: u16,
    //its node is a proven loss for the side that makes the move, as far as the move has learnt (learn_proofs)
    lost: bool,
    //repeat_filter of its node
    repeats: u8,
}

//a list's move with a node: its slot, its place among the node's moves and the list's next link
#[derive(Clone, Copy)]
pub struct Link {
    slot: Slot,
    next: u32,
    place: u32,
}

const UNVISITED_SLOT: Slot = Slot { child: NO_NODE, visits: 0, mean: NO_MEAN, pending: 0, lost: false, repeats: 0 };
const UNLINKED: Link = Link { slot: UNVISITED_SLOT, next: NO_LINK, place: 0 };

impl Node {
    fn new() -> Node {
        Node {
            visit_count: 0,
            in_flight: 0,
            value_sum: 0.0,
            visited_policy_sqrt: 0.0,
            edges_at: 0,
            proof: None,
            children: NO_LINK,
            known_passes: 0,
            known_to: 0,
        }
    }

    pub fn edges(&self) -> Range<usize> {
        let first = (self.edges_at >> 8) as usize;
        first..first + (self.edges_at & 255) as usize
    }

    //a node without moves keeps edges_at 0
    fn set_edges(&mut self, first: usize, count: usize) {
        if count > 0 {
            self.edges_at = (first as u64) << 8 | count as u64;
        }
    }

    pub fn has_edges(&self) -> bool {
        self.edges_at & 255 > 0
    }

    pub fn mean_score(&self) -> f64 {
        self.value_sum / f64::from(self.visit_count)
    }

    //whether a copy of the tree gives the node a slot a move. Not for visits alone: with transpositions a node may have many
    //(repeats that ended at it) before it is expanded, and slots are a node's that has moves
    fn solid_in_a_copy(&self) -> bool {
        self.visit_count >= SOLID_TREE_THRESHOLD && self.has_edges()
    }
}

//python's sum() of floats (3.12+) is neumaier's compensated sum, which differs from a plain loop in the last bits
fn python_sum(mut values: impl Iterator<Item = f64>) -> f64 {
    let Some(mut total) = values.next() else { return 0.0 };
    let mut compensation = 0.0;
    for value in values {
        let sum = total + value;
        compensation += if total.abs() >= value.abs() { (total - sum) + value } else { (value - sum) + total };
        total = sum;
    }
    if compensation != 0.0 && compensation.is_finite() { total + compensation } else { total }
}

//false if the logits were no numbers (a NaN, or an infinity that leaves none for the others): the moves are then equally likely
pub fn softmax(logits: &mut [f32]) -> bool {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    let mut total = 0.0;
    for logit in logits.iter_mut() {
        *logit = (*logit - max).exp();
        total += *logit;
    }
    if !total.is_finite() {
        logits.fill(1.0 / logits.len() as f32);
        return false;
    }
    for weight in logits.iter_mut() {
        *weight /= total;
    }
    true
}

//the value's logit times sharpness
pub fn sharpen(value: f32, sharpness: f64) -> f32 {
    if sharpness == 1.0 {
        return value;
    }
    let value = f64::from(value);
    (1.0 / (1.0 + ((1.0 - value) / value).powf(sharpness))) as f32
}

//a leaf's priors and sharpened value; an answer that is no number would spoil every node it is backed up through, so it gives equal
//priors or a draw's value, and false for the cache
pub fn leaf_answer(logits: &mut [f32], value: f32, settings: &SearchSettings) -> (f32, bool) {
    let priors_are_numbers = softmax(logits);
    let value = sharpen(value, settings.value_sharpness);
    let value_is_number = value.is_finite();
    if !(priors_are_numbers && value_is_number) {
        static SAID: AtomicBool = AtomicBool::new(false);
        if !SAID.swap(true, Ordering::Relaxed) {
            eprintln!("the network gave a NaN or an infinity: a leaf so answered has equal priors, or a draw's value");
        }
    }
    (if value_is_number { value } else { settings.draw as f32 }, priors_are_numbers && value_is_number)
}

//a simulation waiting for the network: its path, the links between its nodes (transpositions only), and its leaf's moves
pub struct PendingLeaf {
    pub path: Vec<usize>,
    pub edges: Vec<usize>,
    pub key: u64,
    pub check: u32, //its position_identity check, which its answer is cached with
    pub moves: MoveList,
    pub turn: Color,
}

struct Answer<'a> {
    priors: &'a [f32],
    value: f32,
}

#[derive(Default)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn write(&mut self, _: &[u8]) {
        unreachable!("only u64 keys")
    }

    fn write_u64(&mut self, key: u64) {
        self.0 = key.wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn finish(&self) -> u64 {
        self.0
    }
}

type KeyMap<V> = HashMap<u64, V, BuildHasherDefault<KeyHasher>>;

//position and fifty-move count as one key: positions differing in the count are not shared, so a fifty-move draw holds for every path
pub fn graph_key(key: u64, halfmoves: u32) -> u64 {
    key ^ u64::from(halfmoves + 1).wrapping_mul(0xc2b2_ae3d_27d4_eb4f)
}

//the fifty-move count as Graph keeps it, saturated below REPEATED: the rule's draw ends the game long before
pub fn halfmove_count(halfmoves: u32) -> u16 {
    halfmoves.min(u32::from(REPEATED - 1)) as u16
}

//in the count a node keeps (and so in its graph_key): the node is its position's repeat node, made for a move that a descent
//first came to as a repeat of a position on its path. Such a node is apart from the position's ordinary node, which every
//other arrival uses: the draws of repeats are its own visits, and never the ordinary node's (lc0 keys its nodes by the
//position's repetitions too). It has no moves until a descent comes by its move without repeating, and is then evaluated
//as its position, the draws it holds staying among its own visits
pub const REPEATED: u16 = 1 << 15;

//the positions of a descent's path that a move from its last node could repeat (a two-fold repetition inside the search): same side
//to move, four plies or more back, no capture or pawn move between. `keys` is the game's positions then the path's from `path_start`,
//the last node's last; `halfmoves` its count
pub struct Repeats<'a> {
    candidates: &'a [u64],
    filter: u128,
}

impl<'a> Repeats<'a> {
    pub fn new(keys: &'a [u64], path_start: usize, halfmoves: u32) -> Repeats<'a> {
        let position = keys.len();
        let lowest = position.saturating_sub(halfmoves as usize + 1).max(path_start);
        let candidates = if position >= lowest + 4 { &keys[lowest..position - 3] } else { &[] };
        let filter = candidates.iter().rev().step_by(2).fold(0, |filter, &key| filter | Self::bit(key));
        Repeats { candidates, filter }
    }

    fn bit(key: u64) -> u128 {
        1 << (key >> 57)
    }

    //false only when the node that a move keeps `filter` of (repeat_filter) repeats none of the positions: its key and count are
    //then not read
    pub fn may_repeat(&self, filter: u8) -> bool {
        filter & COUNTED != 0 && self.filter & (1 << (filter & !COUNTED)) != 0
    }

    pub fn repeats(&self, key: u64, halfmoves: u16) -> bool {
        halfmoves != 0 && self.filter & Self::bit(key) != 0 && self.candidates.iter().rev().step_by(2).any(|&earlier| earlier == key)
    }
}

//in a repeat_filter, that the node's fifty-move count is not 0: a node whose count is 0 repeats no position
const COUNTED: u8 = 1 << 7;

//what a move keeps of its node for Repeats::may_repeat: the 7 bits of its key that Repeats' filter is made of, and whether its
//fifty-move count (halfmove_count) is not 0
pub fn repeat_filter(key: u64, halfmoves: u16) -> u8 {
    (key >> 57) as u8 | if halfmoves != 0 { COUNTED } else { 0 }
}

//the node of every position by graph_key, and each node's fifty-move count (with REPEATED for a repeat node). The count only grows
//along a path, so the graph has no cycles; a repeat of a position on a path is a draw on that path only (Repeats), never in the
//numbers of the position's ordinary node: it is a visit of the position's repeat node, or of the move alone (Tree::repeat_at_move)
#[derive(Clone)]
struct Graph {
    table: KeyMap<u32>,
    halfmoves: Vec<u16>,
    //each node's position_identity check, which a table hit must match; a node of a position whose key another's entry holds is
    //in no entry
    checks: Vec<u32>,
    //the root a line is about to be played from, if it is held (Tree::hold_root)
    held: Option<u32>,
}

impl Graph {
    fn new(root: &Chess) -> Graph {
        let ((key, check), halfmoves) = (position_identity(root), root.halfmoves());
        let mut table = KeyMap::default();
        table.insert(graph_key(key, halfmoves), 0);
        Graph { table, halfmoves: vec![halfmove_count(halfmoves)], checks: vec![check], held: None }
    }

    //the node of the position, if the table holds it
    fn node(&self, key: u64, check: u32, halfmoves: u32) -> Option<u32> {
        self.table.get(&graph_key(key, halfmoves)).copied().filter(|&node| self.checks[node as usize] == check)
    }

    fn bytes(&self) -> usize {
        self.table.capacity() * TABLE_ENTRY_BYTES + self.halfmoves.capacity() * size_of::<u16>() + self.checks.capacity() * size_of::<u32>()
    }
}

//a table entry's key, node and control byte, in a table at most 7/8 full
const TABLE_ENTRY_BYTES: usize = 16;

//a held root's part is kept by a compact only while the tree's vectors take no more than one part in this many of the memory limit
const HELD_SHARE: usize = 8;

const PRIORS_A_POSITION: usize = 40;

//where a generation keeps a position's answer: its priors' start and count, its value, and its position_identity check, which a
//hit must match (a key two positions share would give one the other's answer). 16 bytes, as a usize start alone took
#[derive(Clone, Copy)]
struct Place {
    start: u32,
    check: u32,
    value: f32,
    count: u16,
}

#[derive(Default)]
struct Generation {
    places: KeyMap<Place>,
    priors: Vec<f32>,
}

impl Generation {
    fn get(&self, key: u64, check: u32) -> Option<Answer<'_>> {
        let place = self.places.get(&key).filter(|place| place.check == check)?;
        let start = place.start as usize;
        Some(Answer { priors: &self.priors[start..start + usize::from(place.count)], value: place.value })
    }

    fn clear(&mut self) {
        self.places.clear();
        self.priors.clear();
    }
}

//the network's answers by position: it sees no history, so an answer is the same however the position was reached. In two
//generations: when the newer is full the older is cleared and becomes the newer
pub struct Cache {
    newer: Generation,
    older: Generation,
    generation: usize, //positions the newer generation holds before it becomes the older
    hits: AtomicU64,   //the answers it has given since it was made
}

impl Cache {
    pub fn new(positions: usize) -> Cache {
        Cache { newer: Generation::default(), older: Generation::default(), generation: positions.div_ceil(2), hits: AtomicU64::new(0) }
    }

    fn get(&self, key: u64, check: u32) -> Option<Answer<'_>> {
        let answer = self.newer.get(key, check).or_else(|| self.older.get(key, check))?;
        self.hits.fetch_add(1, Ordering::Relaxed);
        Some(answer)
    }

    pub fn hits(&self) -> u64 {
        self.hits.load(Ordering::Relaxed)
    }

    fn insert(&mut self, key: u64, check: u32, priors: &[f32], value: f32) {
        //full at its positions, or before its priors' starts would pass a u32
        if self.newer.places.len() >= self.generation || self.newer.priors.len() + priors.len() > u32::MAX as usize {
            std::mem::swap(&mut self.older, &mut self.newer);
            self.newer.clear();
        }
        if self.newer.places.capacity() == 0 {
            self.newer.places.reserve(self.generation);
            self.newer.priors.reserve(self.generation * PRIORS_A_POSITION);
        }
        let place = Place { start: self.newer.priors.len() as u32, check, value, count: priors.len() as u16 };
        self.newer.places.insert(key, place);
        self.newer.priors.extend_from_slice(priors);
    }

    pub fn clear(&mut self) {
        self.newer.clear();
        self.older.clear();
    }
}

//a round (lc0's minibatch): leaves to gather for the network, simulations in all (those finished at once too), and descents that may
//end on a leaf already waiting (collisions). Waiting simulations count as visits in the exploration term
#[derive(Clone, Copy)]
pub struct Round {
    pub id: u64, //its leaves wait under it until finish_leaf takes them; rounds may come back in any order
    pub leaves: u32,
    pub simulations: u32,
    pub collisions: u32,
    pub visit_limit: u32,    //the search's simulations, those done and waiting included
    pub memory_limit: usize, //bytes the tree's vectors may take, a growth's copy included; usize::MAX for none
}

//MoveList's capacity: a waiting leaf's expansion needs that many edges
const MOST_MOVES: usize = 256;

//a node's edges are in the order of their priors, the highest first, equal priors in the order the moves came in (python-chess's).
//Of the moves without a node the first is then the one select_edge picks: they all have the same score but for their priors.
//Returns keys sorted so, whose low byte is a move's place among the `priors` it came with
pub fn by_prior<'a>(priors: &[f32], keys: &'a mut [u64; MOST_MOVES]) -> &'a [u64] {
    let keys = &mut keys[..priors.len()];
    for (place, (key, prior)) in keys.iter_mut().zip(priors).enumerate() {
        //the bits of a prior, which is not negative, are in the order of its value
        *key = u64::from(!prior.to_bits()) << 32 | place as u64;
    }
    keys.sort_unstable();
    keys
}

//a node's first HEAD_MOVES edges keep 16 bit priors, the rest 8 bit ones (each at most 1/9): the search reads them so stored (mcts.py
//too). Each is the nearest to the prior, so the head's stay in order and the tail's, but a tail prior may top the head's last
pub const HEAD_MOVES: usize = 8;
//the 16 bit format's low end: 2^-31, 5 bits of exponent above 11 of significand
const HEAD_LOW: u32 = 96 << 11;
//the 8 bit format's exponents are 2^-18 to 2^-4, above 4 bits of significand
const TAIL_LOW: u32 = 108;
const TAIL_HIGH: u32 = TAIL_LOW + 15;

//a prior in [0, 1] rounded to the nearest 16 bit one; 0 for those below 2^-31
pub fn head_code(prior: f32) -> u16 {
    let rounded = prior.to_bits().saturating_add(1 << 11) >> 12;
    rounded.saturating_sub(HEAD_LOW).min(u32::from(u16::MAX)) as u16
}

//without a branch: the search reads one a move it scores
#[inline(always)]
pub fn head_prior(code: u16) -> f32 {
    f32::from_bits(((u32::from(code) + HEAD_LOW) << 12) & 0u32.wrapping_sub(u32::from(code != 0)))
}

//a prior past the head rounded to the nearest 8 bit one; 0 for those below 2^-18
pub fn tail_code(prior: f32) -> u8 {
    let bits = prior.to_bits().saturating_add(1 << 18);
    match bits >> 23 {
        exponent if exponent <= TAIL_LOW => 0,
        exponent if exponent > TAIL_HIGH => 255,
        exponent => ((exponent - TAIL_LOW) << 4 | (bits >> 19 & 15)) as u8,
    }
}

#[inline(always)]
pub fn tail_prior(code: u8) -> f32 {
    f32::from_bits(((u32::from(code >> 4) + TAIL_LOW) << 23 | u32::from(code & 15) << 19) & 0u32.wrapping_sub(u32::from(code != 0)))
}

//the prior the search keeps for the move of `rank` in by_prior's order
pub fn stored_prior(rank: usize, prior: f32) -> f32 {
    if rank < HEAD_MOVES { head_prior(head_code(prior)) } else { tail_prior(tail_code(prior)) }
}

//whether the places of a node's moves with a node are the first ones of its head and of its tail, as select_edge's picks leave them
pub fn first_of_head_and_tail(places: &[usize]) -> bool {
    let head = places.iter().take_while(|&&place| place < HEAD_MOVES).count();
    places[..head].iter().copied().eq(0..head) && places[head..].iter().copied().eq(HEAD_MOVES..HEAD_MOVES + places.len() - head)
}

fn node_fits(nodes: usize) -> bool {
    nodes < NO_NODE as usize
}

//the capacity a vector grows to for `needed` elements of `bytes` each: doubling, but no further than a new allocation of `spare`
//bytes (made while the old one is held) allows; None if `needed` does not fit
fn grown_capacity(capacity: usize, needed: usize, bytes: usize, spare: usize) -> Option<usize> {
    if needed <= capacity {
        return Some(capacity);
    }
    let capacity = needed.max(2 * capacity).min(spare / bytes);
    (capacity >= needed).then_some(capacity)
}

fn reserve_to<T>(vector: &mut Vec<T>, capacity: usize) {
    if capacity > vector.capacity() {
        vector.reserve_exact(capacity - vector.len());
    }
}

pub type Vectors = (Vec<Node>, Vec<u64>, Vec<PackedMove>, Vec<f32>, Vec<Link>, Vec<Slot>);

const ABORT_CHECKS: usize = 4096;

fn aborted(item: usize, abort: Option<&AtomicBool>) -> bool {
    item.is_multiple_of(ABORT_CHECKS) && abort.is_some_and(|abort| abort.load(Ordering::Relaxed))
}

//fewer items than this are copied on one thread; the tests' small trees take several
const PARALLEL_ITEMS: usize = if cfg!(test) { 64 } else { 16384 };

const PARTS_A_THREAD: usize = 16;

//a subtree (its node, the places of the moves down to it) or a candidate leaf, for one of stale_candidates' threads
enum Part {
    Subtree(usize, Vec<u16>),
    Leaf(Vec<u16>),
}

pub struct Tree {
    pub board: Chess,   //the root's position
    pub keys: Vec<u64>, //the position_key of every position of the game, the root's last
    pub nodes: Vec<Node>,
    root: usize, //the root's node: 0 but after move_root, until compact
    node_keys: Vec<u64>,
    //the edges: every expanded node's moves with their priors, in the order of by_prior
    moves: Vec<PackedMove>,
    priors: Vec<f32>,        //as the network gives them, read as f64s
    noised_priors: Vec<f64>, //the root's once add_root_noise has mixed its noise in; empty without
    links: Vec<Link>,
    slots: Vec<Slot>,
    //the last round's memory limit, which make_solid stays within
    memory_limit: usize,
    //the simulations waiting for the network by round (Round's id), in the order of the round's boards
    pending: Vec<(u64, VecDeque<PendingLeaf>)>,
    logits: Vec<f32>,
    //no room for another simulation (make_room): the search ends as at its simulations, until a move is played
    pub full: bool,
    graph: Option<Graph>,
}

impl Tree {
    pub fn new(board: Chess, keys: Vec<u64>) -> Tree {
        let root_key = *keys.last().expect("the root's key");
        Tree {
            board,
            keys,
            nodes: vec![Node::new()],
            root: 0,
            node_keys: vec![root_key],
            moves: Vec::new(),
            priors: Vec::new(),
            noised_priors: Vec::new(),
            links: vec![UNLINKED],
            slots: Vec::new(),
            memory_limit: usize::MAX,
            pending: Vec::new(),
            logits: Vec::new(),
            full: false,
            graph: None,
        }
    }

    pub fn with_transpositions(mut self, transpositions: bool) -> Tree {
        assert_eq!(self.nodes.len(), 1, "transpositions from a tree's start");
        self.graph = transpositions.then(|| Graph::new(&self.board));
        self
    }

    //room for one more simulation: its node, and the moves of every leaf that may be expanded before the next look, within the nodes' u32
    //indices and the memory limit. Under a limit the vectors are grown here (grown_capacity), so that no push grows them past it
    fn make_room(&mut self, memory_limit: usize) -> bool {
        self.memory_limit = memory_limit;
        if !node_fits(self.nodes.len()) || self.links.len() >= SOLID as usize {
            return false;
        }
        if memory_limit == usize::MAX {
            return true;
        }
        let graph_node_bytes = if self.graph.is_some() { size_of::<u16>() + size_of::<u32>() } else { 0 };
        let node_bytes = size_of::<Node>() + size_of::<u64>() + graph_node_bytes;
        let Some(nodes) =
            grown_capacity(self.nodes.capacity().min(self.node_keys.capacity()), self.nodes.len() + 1, node_bytes, self.spare_bytes())
        else {
            return false;
        };
        reserve_to(&mut self.nodes, nodes);
        reserve_to(&mut self.node_keys, nodes);
        //a link for this simulation's move and one for each waiting leaf's (the links that link_known_moves gives a list's moves
        //take what room is left)
        let Some(links) =
            grown_capacity(self.links.capacity(), self.links.len() + self.pending() + 1, size_of::<Link>(), self.spare_bytes())
        else {
            return false;
        };
        reserve_to(&mut self.links, links);
        if let Some(graph) = &mut self.graph {
            reserve_to(&mut graph.halfmoves, nodes);
            reserve_to(&mut graph.checks, nodes);
        }
        //the table doubles when full, its new room made while the old is held
        if let Some(graph) = &self.graph
            && graph.table.len() == graph.table.capacity()
        {
            let more = graph.table.capacity().max(1024);
            if self.spare_bytes() < 2 * more * TABLE_ENTRY_BYTES {
                return false;
            }
            self.graph.as_mut().expect("the graph").table.reserve(more);
        }
        let edge_bytes = size_of::<PackedMove>() + size_of::<f32>();
        let capacity = self.moves.capacity().min(self.priors.capacity());
        let needed = self.moves.len() + (self.pending() + 1) * MOST_MOVES;
        let Some(edges) = grown_capacity(capacity, needed, edge_bytes, self.spare_bytes()) else {
            return false;
        };
        reserve_to(&mut self.moves, edges);
        reserve_to(&mut self.priors, edges);
        //one more node's moves of slots, for make_solid
        if let Some(slots) = grown_capacity(self.slots.capacity(), self.slots.len() + MOST_MOVES, size_of::<Slot>(), self.spare_bytes()) {
            reserve_to(&mut self.slots, slots);
        }
        true
    }

    fn spare_bytes(&self) -> usize {
        self.memory_limit.saturating_sub(self.allocated_bytes())
    }

    pub fn allocated_bytes(&self) -> usize {
        self.nodes.capacity() * size_of::<Node>()
            + self.node_keys.capacity() * size_of::<u64>()
            + self.moves.capacity() * size_of::<PackedMove>()
            + self.priors.capacity() * size_of::<f32>()
            + self.links.capacity() * size_of::<Link>()
            + self.slots.capacity() * size_of::<Slot>()
            + self.graph.as_ref().map_or(0, Graph::bytes)
    }

    pub fn root(&self) -> &Node {
        &self.nodes[self.root]
    }

    pub fn root_index(&self) -> usize {
        self.root
    }

    fn prior(&self, edge: usize) -> f64 {
        let root = self.root().edges();
        if !self.noised_priors.is_empty() && root.contains(&edge) {
            self.noised_priors[edge - root.start]
        } else {
            f64::from(self.priors[edge])
        }
    }

    pub fn chess_move(&self, edge: usize) -> PackedMove {
        self.moves[edge]
    }

    //a move's slot by its name
    fn slot(&self, link: u32) -> &Slot {
        if listed(link) { &self.links[link as usize].slot } else { &self.slots[(link & !SOLID) as usize] }
    }

    fn slot_mut(&mut self, link: u32) -> &mut Slot {
        if listed(link) { &mut self.links[link as usize].slot } else { &mut self.slots[(link & !SOLID) as usize] }
    }

    //a move's node by its name (NO_NODE for a solid slot without one)
    fn link_child(&self, link: u32) -> u32 {
        self.slot(link).child
    }

    fn link_of(&self, node: usize, edge: usize) -> u32 {
        let place = edge - self.nodes[node].edges().start;
        let children = self.nodes[node].children;
        if !listed(children) {
            let link = children + place as u32;
            return if self.link_child(link) == NO_NODE { NO_LINK } else { link };
        }
        let mut link = children;
        while link != NO_LINK && (self.links[link as usize].place as usize) < place {
            link = self.links[link as usize].next;
        }
        if link != NO_LINK && self.links[link as usize].place as usize == place { link } else { NO_LINK }
    }

    //the node's moves with a node in their order, each as (its place among the node's moves, its name)
    pub fn linked(&self, node: usize) -> TreeLinked<'_> {
        let children = self.nodes[node].children;
        let solid = if listed(children) {
            &[][..]
        } else {
            let first = (children & !SOLID) as usize;
            &self.slots[first..first + self.nodes[node].edges().len()]
        };
        TreeLinked { links: &self.links, children, at: if listed(children) { children } else { 0 }, solid }
    }

    //a move's visits by its name: its node's, or with transpositions the move's own (its node counts every path's)
    fn move_visits(&self, link: u32) -> u32 {
        match (link, &self.graph) {
            (NO_LINK, _) => 0,
            (_, Some(_)) => self.own_visits(link),
            (_, None) => self.nodes[self.link_child(link) as usize].visit_count,
        }
    }

    pub fn child_index(&self, node: usize, edge: usize) -> Option<usize> {
        let link = self.link_of(node, edge);
        (link != NO_LINK).then(|| self.link_child(link) as usize)
    }

    pub fn child(&self, node: usize, edge: usize) -> Option<&Node> {
        self.child_index(node, edge).map(|child| &self.nodes[child])
    }

    pub fn visits(&self, node: usize, edge: usize) -> u32 {
        self.move_visits(self.link_of(node, edge))
    }

    //the link a waiting leaf's path holds for a move of the node, renamed if the node was made solid since
    fn current_link(&self, node: usize, link: u32) -> u32 {
        let children = self.nodes[node].children;
        if !listed(children) && listed(link) { children + self.links[link as usize].place } else { link }
    }

    //the node's list copied into slots, one a move; under a memory limit only into the room make_room made
    fn make_solid(&mut self, node: usize) {
        let moves = self.nodes[node].edges().len();
        let head = self.nodes[node].children;
        if !listed(head) || moves == 0 || (self.memory_limit != usize::MAX && self.slots.len() + moves > self.slots.capacity()) {
            return;
        }
        let first = self.slots.len();
        self.slots.resize(first + moves, UNVISITED_SLOT);
        let mut link = head;
        while link != NO_LINK {
            let Link { slot, next, place } = self.links[link as usize];
            self.slots[first + place as usize] = slot;
            link = next;
        }
        self.nodes[node].children = first as u32 | SOLID;
    }

    fn own_visits(&self, link: u32) -> u32 {
        if link == NO_LINK { 0 } else { self.slot(link).visits }
    }

    //whether a descent that came to an expanded node by the move `link` stops there, the move's visit taking the node's mean:
    //at the move's first visit
    fn stops_at(&self, link: u32) -> bool {
        self.move_visits(link) == 0
    }

    //whether a pass of link_known_moves is due to the node: its visits have reached those of a pass it has not had
    fn known_pass_due(&self, node: usize) -> bool {
        let (passes, visits) = (u32::from(self.nodes[node].known_passes), self.nodes[node].visit_count);
        passes < KNOWN_PASSES && u64::from(visits) >= known_pass_due_at(passes)
    }

    //with transpositions, when a descent comes to a node that a pass is due to (known_pass_due: at KNOWN_FIRST_VISITS visits,
    //then at four times as many, and so on): each of its moves without a node takes the node its position has, if other paths
    //have visited one. The move holds the node's mean of that moment, and whether the node is a proven loss: selection then
    //weighs the move by that mean where it would weigh a move nothing is known of, which matters for the moves of small priors
    //that wait long for a first visit; the first visit still only takes the node's mean, as any move's first visit of a node
    //does. In a list the move gets a link at its place, like any other move's; a solid node has its slot. Under a memory limit
    //a list takes only the links there is room for (make_room's). Most positions a move can transpose into are first reached
    //after the node's first pass, hence the later ones, and the node then counts every pass its visits have reached, so that
    //one made late makes up for those before it. `board` is the node's position.
    //lc0 has no such step: its moves learn of a shared position when first selected.
    //A solid node's selection stops at its first move without a node (the best of those nothing is known of); known_to tells
    //it how far past that one a move with a node may stand, and only grows. A list's selection weighs every link
    fn link_known_moves(&mut self, node: usize, board: &Chess) {
        let children = self.nodes[node].children;
        let mut with_node = [false; MOST_MOVES];
        for (place, _) in self.linked(node) {
            with_node[place] = true;
        }
        let mut known_to = usize::from(self.nodes[node].known_to);
        for (place, edge) in self.nodes[node].edges().enumerate() {
            if with_node[place] {
                continue;
            }
            //a list's links stay below SOLID, and under a memory limit within make_room's, which the descent's own move and the
            //waiting leaves' keep
            let within_limit = self.memory_limit == usize::MAX || self.links.len() + self.pending() + 1 < self.links.capacity();
            if listed(children) && !(within_limit && self.links.len() + 1 < SOLID as usize) {
                break;
            }
            let mut after = board.clone();
            after.play_unchecked(self.moves[edge].to_move(board));
            let ((key, check), halfmoves) = (position_identity(&after), after.halfmoves());
            let known = self.graph.as_ref().and_then(|graph| graph.node(key, check, halfmoves));
            if let Some(child) = known.filter(|&child| self.nodes[child as usize].visit_count > 0) {
                let found = &self.nodes[child as usize];
                let slot = Slot {
                    child,
                    //of a proven node its proven score, as learn_proofs gives a move
                    mean: found.proof.map_or(found.mean_score() as f32, |proof| proof.value as f32),
                    lost: found.proof.is_some_and(|proof| proof.outcome == Outcome::Loss),
                    repeats: repeat_filter(key, halfmove_count(halfmoves)),
                    ..UNVISITED_SLOT
                };
                if listed(children) {
                    self.put_in_list(node, place as u32, slot);
                } else {
                    self.slots[(children & !SOLID) as usize + place] = slot;
                }
                known_to = known_to.max(place + 1);
            }
        }
        self.nodes[node].known_passes = known_passes_due(self.nodes[node].visit_count) as u8;
        self.nodes[node].known_to = known_to as u8;
    }

    //a link for the move at `place` of the node's list, which has none there, with the move's slot: put in at its place, the
    //links being in the moves' order. Returns the link
    fn put_in_list(&mut self, node: usize, place: u32, slot: Slot) -> u32 {
        let made = self.links.len() as u32;
        let (mut previous, mut next) = (NO_LINK, self.nodes[node].children);
        while next != NO_LINK && self.links[next as usize].place < place {
            (previous, next) = (next, self.links[next as usize].next);
        }
        self.links.push(Link { slot, next, place });
        if previous == NO_LINK {
            self.nodes[node].children = made;
        } else {
            self.links[previous as usize].next = made;
        }
        made
    }

    //with transpositions: the move `link` of `parent` takes its node's mean as a descent passes it (other paths may have visited the
    //node since the move last did): the move's visits at the mean it held go out of the parent's sum and at the node's mean now
    //come in. No visit is counted: lc0 stops the descent and spends one on this, once the two are 0.01 of its score apart
    fn take_mean(&mut self, parent: usize, link: u32, node: usize) {
        self.hold_mean(parent, link, self.nodes[node].mean_score() as f32);
    }

    //the move `link` of `parent` holds `mean` from now on, the parent's sum as if it always had (take_mean)
    fn hold_mean(&mut self, parent: usize, link: u32, mean: f32) {
        let Slot { visits, mean: old, .. } = *self.slot(link);
        if self.nodes[parent].proof.is_none() {
            self.nodes[parent].value_sum += f64::from(visits) * (f64::from(old) - f64::from(mean));
        }
        self.slot_mut(link).mean = mean;
    }

    pub fn pending(&self) -> usize {
        self.pending.iter().map(|(_, leaves)| leaves.len()).sum()
    }

    pub fn round_moves(&self, round: u64) -> impl Iterator<Item = (&[Move], Color)> {
        self.pending
            .iter()
            .filter(move |(id, _)| *id == round)
            .flat_map(|(_, leaves)| leaves.iter().map(|leaf| (&leaf.moves[..], leaf.turn)))
    }

    //the round's waiting leaves, in the room of a round whose leaves are all back if it has none
    fn round_leaves(&mut self, round: u64) -> &mut VecDeque<PendingLeaf> {
        let waiting = self.pending.iter().position(|(id, leaves)| *id == round && !leaves.is_empty());
        let slot = match waiting.or_else(|| self.pending.iter().position(|(_, leaves)| leaves.is_empty())) {
            Some(slot) => slot,
            None => {
                self.pending.push((round, VecDeque::new()));
                self.pending.len() - 1
            }
        };
        self.pending[slot].0 = round;
        &mut self.pending[slot].1
    }

    fn proven_lost(&self, node: usize, edge: usize) -> bool {
        self.child(node, edge).and_then(|child| child.proof).is_some_and(|proof| proof.outcome == Outcome::Loss)
    }

    //the visits of the root's two most visited moves, leaving out proven losses (most_visited_edge puts them last)
    pub fn two_most_visits(&self) -> (u32, u32) {
        let (mut most, mut second) = (0, 0);
        let root = self.root;
        for visits in self.root().edges().filter(|&edge| !self.proven_lost(root, edge)).map(|edge| self.visits(root, edge)) {
            if visits > most {
                (most, second) = (visits, most);
            } else if visits > second {
                second = visits;
            }
        }
        (most, second)
    }

    //mcts.select_child, with the simulations waiting under a child counted in its visits (lc0's n started); an edge without a node is a
    //child without visits. A proven loss is passed over while any other move is left. With transpositions a move is weighed by what it
    //holds (move_value), and one that repeats a position of the path (`repeats`) is worth a draw. Returns the edge and its move's name
    //(NO_LINK for a list's move without a node, a solid slot's whether it has a node or not)
    fn select_edge(&self, node: usize, settings: &SearchSettings, repeats: Option<&Repeats>) -> (usize, u32) {
        let scan = self.scan(node, settings);
        let (mut best, mut best_u, mut best_link) = (0, f64::NEG_INFINITY, NO_LINK);
        self.each_weighed(node, scan.noised, |index, link, prior, slot| {
            if let Some(u) = self.move_value(&scan, repeats, index, prior, slot)
                && u > best_u
            {
                (best, best_u, best_link) = (index, u, link);
                self.prefetch_move(&scan, slot.child);
            }
        });
        (self.nodes[node].edges().start + best, best_link)
    }

    //select_edge for a node that several descents in a row come to (walk_moves): its move, the scan it was weighed by, and the
    //highest values among the moves weighed before it and among those weighed after it. The move stays select_edge's choice
    //while its value is above the first and not below the second
    fn select_with_rivals(&self, node: usize, settings: &SearchSettings, repeats: Option<&Repeats>) -> (usize, u32, Scan, (f64, f64)) {
        let scan = self.scan(node, settings);
        let (mut best, mut best_u, mut best_link) = (0, f64::NEG_INFINITY, NO_LINK);
        let (mut before, mut after) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
        self.each_weighed(node, scan.noised, |index, link, prior, slot| {
            let Some(u) = self.move_value(&scan, repeats, index, prior, slot) else { return };
            if u > best_u {
                (before, after) = (before.max(best_u).max(after), f64::NEG_INFINITY);
                (best, best_u, best_link) = (index, u, link);
                self.prefetch_move(&scan, slot.child);
            } else {
                after = after.max(u);
            }
        });
        (self.nodes[node].edges().start + best, best_link, scan, (before, after))
    }

    //select_with_rivals' two values for the move at `place`, whichever move selection would take: None if selection does not
    //weigh the move at all
    fn rivals(&self, node: usize, scan: &Scan, repeats: Option<&Repeats>, place: usize) -> Option<(f64, f64)> {
        let (mut before, mut after, mut met) = (f64::NEG_INFINITY, f64::NEG_INFINITY, false);
        self.each_weighed(node, scan.noised, |index, _, prior, slot| {
            if index == place {
                met = true;
            } else if let Some(u) = self.move_value(scan, repeats, index, prior, slot) {
                if met { after = after.max(u) } else { before = before.max(u) }
            }
        });
        met.then_some((before, after))
    }

    //how many more descents in a row select_edge would send down the node's move at `place` (its name `link`, its prior `prior`)
    //after one that went down it and is not counted there yet, at most `most`: each of them finds one more waiting at the move,
    //and the move is taken while its value stays above the best before it and not below the best after it (`rivals`). The value
    //only falls as more wait, so the last number that holds is looked for by doubling and halving
    fn more_in_a_row(&self, scan: &Scan, repeats: Option<&Repeats>, (place, prior, link): (usize, f32, u32), rivals: (f64, f64), most: u32) -> u32 {
        let slot = *self.slot(link);
        let holds = |more: u32| {
            self.move_value_after(scan, repeats, place, prior, &slot, more).is_some_and(|u| u > rivals.0 && u >= rivals.1)
        };
        if most == 0 || !holds(1) {
            return 0;
        }
        if holds(most) {
            return most;
        }
        let (mut held, mut failed) = (1, most);
        while held * 2 < failed && holds(held * 2) {
            held *= 2;
        }
        failed = failed.min(held * 2);
        while failed - held > 1 {
            let middle = held + (failed - held) / 2;
            if holds(middle) { held = middle } else { failed = middle }
        }
        held
    }

    //the node's moves that selection weighs, in the order it weighs them: `weigh` is given each one's place among the node's
    //moves, its name (NO_LINK for a list's move without a node), its prior and its slot (UNVISITED_SLOT for a move without a node)
    #[inline(always)]
    fn each_weighed(&self, node: usize, noised: bool, mut weigh: impl FnMut(usize, u32, f32, &Slot)) {
        let parent = &self.nodes[node];
        let edges = parent.edges();
        let priors = &self.priors[edges.clone()];
        let heads = priors.len().min(HEAD_MOVES);
        let children = parent.children;
        //the head's moves, then the tail's: of each one's moves without a node the first has the highest prior. A tail move without a
        //node is looked at only with a prior above the head's first move without one (SharedTree::select_edge's reasons). The root
        //with noise has its priors out of order: every move is looked at
        let (mut index, mut head_unvisited) = (0, f32::NEG_INFINITY);
        if listed(children) {
            //every link is weighed, in the moves' order: a move that link_known_moves gave a node may stand anywhere among those
            //without one. Of the moves without a node between the links, from `from` up to the next link's, the head's first and
            //the tail's first are weighed
            let (mut link, mut from) = (children, 0);
            let (mut head_weighed, mut tail_weighed) = (false, false);
            loop {
                let to = if link == NO_LINK { priors.len() } else { self.links[link as usize].place as usize };
                if noised {
                    for index in from..to {
                        weigh(index, NO_LINK, priors[index], &UNVISITED_SLOT);
                    }
                } else {
                    if from < to.min(heads) && !head_weighed {
                        (head_weighed, head_unvisited) = (true, priors[from]);
                        weigh(from, NO_LINK, priors[from], &UNVISITED_SLOT);
                    }
                    let tail = from.max(heads);
                    if tail < to && !tail_weighed {
                        tail_weighed = true;
                        if priors[tail] > head_unvisited {
                            weigh(tail, NO_LINK, priors[tail], &UNVISITED_SLOT);
                        }
                    }
                }
                if link == NO_LINK {
                    break;
                }
                let Link { slot, next, .. } = &self.links[link as usize];
                weigh(to, link, priors[to], slot);
                (link, from) = (*next, to + 1);
            }
        } else {
            let slots = &self.slots[(children & !SOLID) as usize..][..priors.len()];
            //the head's moves the scan jumped over from its first move without a node (from skipped_from to the head's end), and
            //where it stopped in the tail
            let (mut skipped_from, mut stopped_at) = (usize::MAX, priors.len());
            while index < priors.len() {
                if index >= heads && priors[index] <= head_unvisited {
                    stopped_at = index;
                    break;
                }
                let slot = &slots[index];
                weigh(index, children + index as u32, priors[index], slot);
                if slot.child != NO_NODE || noised {
                    index += 1;
                } else if index < heads {
                    skipped_from = index + 1;
                    (index, head_unvisited) = (heads, priors[index]);
                } else {
                    stopped_at = index + 1;
                    break;
                }
            }
            //the moves link_known_moves gave a node may stand among those the scan passed over: each is looked at too. A move
            //without a node there is behind one of a higher prior the scan has weighed
            let known_to = usize::from(parent.known_to);
            for index in (skipped_from..heads.min(known_to)).chain(stopped_at.max(heads)..known_to) {
                let slot = &slots[index];
                if slot.child != NO_NODE {
                    weigh(index, children + index as u32, priors[index], slot);
                }
            }
        }
    }

    //what select_edge's scores of the node's moves are made of
    fn scan(&self, node: usize, settings: &SearchSettings) -> Scan {
        let parent = &self.nodes[node];
        let c_puct =
            settings.c_puct + settings.c_puct_factor * ((f64::from(parent.visit_count) + settings.c_puct_base) / settings.c_puct_base).ln();
        let children_visits = parent.visit_count.saturating_sub(1).max(1);
        Scan {
            c_puct,
            sqrt_children_visits: f64::from(children_visits).sqrt(),
            first_play_urgency: (1.0 - parent.mean_score()) - settings.fpu_reduction * parent.visited_policy_sqrt,
            noised: node == self.root && !self.noised_priors.is_empty(),
            transpositions: self.graph.is_some(),
            draw: settings.draw,
        }
    }

    //select_edge's value of a move from its prior and its slot (UNVISITED_SLOT for a move without a node); None for a proven loss,
    //never chosen. Without transpositions mcts.py's, from the node's own numbers. With them from what the move holds, its node
    //not read: the mean it holds, or as a move without a node while it holds none (its node is being evaluated for the first
    //time), over its own visits and the descents through it that wait. Only a move whose filter says its node may repeat a
    //position of the path has the node's key read
    #[inline(always)]
    fn move_value(&self, scan: &Scan, repeats: Option<&Repeats>, index: usize, prior: f32, slot: &Slot) -> Option<f64> {
        self.move_value_after(scan, repeats, index, prior, slot, 0)
    }

    //move_value of a move that `more` descents have gone down since its counts were read, each waiting there (more_in_a_row):
    //of a move with a node, as only such a move has been gone down
    #[inline(always)]
    fn move_value_after(&self, scan: &Scan, repeats: Option<&Repeats>, index: usize, prior: f32, slot: &Slot, more: u32) -> Option<f64> {
        let prior = if scan.noised { self.noised_priors[index] } else { f64::from(prior) };
        if slot.child == NO_NODE {
            //sqrt_children_visits / 1.0 is sqrt_children_visits: no division
            return Some(scan.first_play_urgency + (scan.c_puct * prior * scan.sqrt_children_visits));
        }
        let id = slot.child as usize;
        if !scan.transpositions {
            let child = &self.nodes[id];
            if child.proof.is_some_and(|proof| proof.outcome == Outcome::Loss) {
                return None;
            }
            let q = if child.visit_count > 0 { child.mean_score() } else { scan.first_play_urgency };
            let started = child.visit_count + child.in_flight + more;
            return Some(q + (scan.c_puct * prior * (scan.sqrt_children_visits / f64::from(1 + started))));
        }
        if slot.lost {
            return None;
        }
        let repeat = repeats.is_some_and(|repeats| {
            repeats.may_repeat(slot.repeats) && {
                repeats.repeats(self.node_keys[id], self.graph.as_ref().expect("the graph").halfmoves[id])
            }
        });
        let q = if repeat {
            1.0 - scan.draw
        } else if slot.mean == NO_MEAN {
            scan.first_play_urgency
        } else {
            f64::from(slot.mean)
        };
        let started = slot.visits + u32::from(slot.pending) + more;
        Some(q + (scan.c_puct * prior * (scan.sqrt_children_visits / f64::from(1 + started))))
    }

    //asks for the lines a descent through the move's node `child` reads first, while the node's other moves are weighed:
    //without transpositions its edges and moves (its own line was read to weigh it), with them its own line
    #[inline(always)]
    fn prefetch_move(&self, scan: &Scan, child: u32) {
        if child == NO_NODE {
            return;
        }
        if !scan.transpositions {
            let node = &self.nodes[child as usize];
            if node.has_edges() {
                self.prefetch_edges(node.edges().start, node.children);
            }
            return;
        }
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            //SAFETY: sse is part of x86_64, and a prefetch reads nothing the program sees
            unsafe { _mm_prefetch::<_MM_HINT_T0>(self.nodes.as_ptr().wrapping_add(child as usize).cast()) };
        }
    }

    //prefetches the priors from edge `first` on and the first link or slots of `moves` (a node's children)
    #[inline(always)]
    fn prefetch_edges(&self, first: usize, moves: u32) {
        #[cfg(target_arch = "x86_64")]
        {
            use std::arch::x86_64::{_MM_HINT_T0, _mm_prefetch};
            let line: *const i8 = if listed(moves) {
                self.links.as_ptr().wrapping_add(moves as usize).cast()
            } else {
                self.slots.as_ptr().wrapping_add((moves & !SOLID) as usize).cast()
            };
            //SAFETY: sse is part of x86_64, and a prefetch reads nothing the program sees, a pointer past the vectors too
            unsafe {
                _mm_prefetch::<_MM_HINT_T0>(self.priors.as_ptr().wrapping_add(first).cast());
                if moves != NO_LINK {
                    _mm_prefetch::<_MM_HINT_T0>(line);
                }
            }
        }
    }

    //the node of the parent's move `edge` (select_edge's name for it), made if the move has none yet, and the move's name; board is the
    //node's position. With transpositions an existing node of the same position and fifty-move count is the move's: the position's
    //repeat node (REPEATED) if the descent comes to it as a repeat of its path (`repeat`), else its ordinary one
    fn child_node(&mut self, parent: usize, edge: usize, link: u32, board: &Chess, repeat: bool) -> (usize, u32) {
        //select_edge names no move when it chose none (every move a proven loss, the first taken): its node if it has one
        let link = if link == NO_LINK { self.link_of(parent, edge) } else { link };
        if link != NO_LINK && self.link_child(link) != NO_NODE {
            return (self.link_child(link) as usize, link);
        }
        let (key, check) = position_identity(board);
        let count = halfmove_count(board.halfmoves()) | if repeat { REPEATED } else { 0 };
        let shared = self.graph.as_ref().and_then(|graph| graph.node(key, check, u32::from(count)));
        let child = shared.unwrap_or_else(|| {
            let child = self.nodes.len() as u32;
            if let Some(graph) = &mut self.graph {
                graph.halfmoves.push(count);
                graph.checks.push(check);
                //an entry of another position with the key keeps its node
                graph.table.entry(graph_key(key, u32::from(count))).or_insert(child);
            }
            self.nodes.push(Node::new());
            self.node_keys.push(key);
            child
        });
        let place = (edge - self.nodes[parent].edges().start) as u32;
        let children = self.nodes[parent].children;
        let slot = Slot { child, repeats: repeat_filter(key, count), ..UNVISITED_SLOT };
        if !listed(children) {
            self.slots[(children & !SOLID) as usize + place as usize] = slot;
            return (child as usize, children + place);
        }
        (child as usize, self.put_in_list(parent, place, slot))
    }

    //mcts.descend and finish until the round has its leaves or simulations, the leaves' boards added to boards; a leaf that needs no
    //network (a game's result, a cached answer) is finished at once. A collision counts as waiting along its path (add_in_flight) so
    //the next descents turn elsewhere, and is taken off at the end. Returns the leaves gathered.
    //The round's descents are those of one descent from the root after another, in that order and with those choices: the tests'
    //gather_by_descents, which this equals number for number. But the descents are not each walked from the root: a node that
    //several of them would pass in a row is passed once (walk_moves)
    pub fn gather(
        &mut self,
        round: &Round,
        settings: &SearchSettings,
        tables: Option<&Tables>,
        cache: Option<&Cache>,
        boards: &mut Vec<u8>,
    ) -> u32 {
        let mut gathering = Gathering {
            round: *round,
            settings: *settings,
            tables,
            cache,
            boards,
            root_keys: self.keys.len(),
            root_covered: tables.is_some_and(|tables| tables.covers(&self.board)),
            path: Vec::new(),
            edges: Vec::new(),
            gathered: 0,
            simulations: 0,
            collisions: Vec::new(),
            collided: 0,
            started: false,
        };
        //the most descents a walk from the root is given. Any number leaves the same tree: it only bounds the runs, and a run
        //that a descent finished at once cuts short was counted for nothing. So a walk is given twice the descents that waited
        //in the last one, and one: where most descents are finished at once (endings) each goes down alone, as before
        let mut most = u32::MAX;
        while self.may_start(&mut gathering) {
            //the descents that may follow one another from here with no result between them: those that may end on a new
            //leaf, and the collisions the round may still have
            let waiting = self.root().visit_count as usize + self.pending();
            let room = (round.visit_limit as usize - waiting).min(u32::MAX as usize) as u32;
            let leaves = (round.leaves - gathering.gathered).min(round.simulations - gathering.simulations).min(room);
            let descents = leaves.saturating_add(round.collisions - gathering.collided).min(most);
            let waited_before = gathering.gathered + gathering.collided;
            gathering.path.clear();
            gathering.path.push(self.root);
            gathering.edges.clear();
            let mut board = self.board.clone();
            if matches!(self.arrive(&mut gathering, descents, &mut board), Walk::Ended) {
                break;
            }
            most = (gathering.gathered + gathering.collided - waited_before).saturating_mul(2).saturating_add(1);
        }
        for (path, edges, count) in std::mem::take(&mut gathering.collisions) {
            self.take_off_in_flight(&path, &edges, count);
        }
        gathering.gathered
    }

    //whether the round may start another descent, as gather_by_descents asks before each one: it is short of leaves and
    //simulations, the search of visits, and there is room for one more simulation (the root's own evaluation always fits, so that
    //a full search still has moves to report)
    fn may_start(&mut self, gathering: &mut Gathering) -> bool {
        let round = &gathering.round;
        let short = gathering.gathered < round.leaves
            && gathering.simulations < round.simulations
            && self.root().visit_count as usize + self.pending() < round.visit_limit as usize;
        if !short {
            return false;
        }
        if self.root().has_edges() && !self.make_room(round.memory_limit) {
            self.full = true;
            return false;
        }
        gathering.started = true;
        true
    }

    //`descents` descents in a row have come to the path's last node, whose position is `board` and whose key is the last of
    //self.keys: what gather_by_descents does with a descent once it is at a node. The first of them was let start; any other is
    //asked for (may_start) when its turn comes
    fn arrive(&mut self, gathering: &mut Gathering, descents: u32, board: &mut Chess) -> Walk {
        let node = *gathering.path.last().expect("the root at least");
        let has_moves = self.nodes[node].has_edges();
        //the root's moves are searched whatever the root is (it is never proven)
        if let Some(proof) = self.nodes[node].proof.filter(|_| !(has_moves && node == self.root)) {
            self.finished_at_once(gathering);
            self.back_up(&gathering.path, &gathering.edges, 1.0 - proof.value, 0);
            //with transpositions this parent may not have met the proof, made on another path
            if self.graph.is_some() && gathering.settings.certainty {
                self.propagate_proofs(&gathering.path);
            }
            self.learn_proofs(&gathering.path, &gathering.edges);
            return Walk::Interrupted;
        }
        if has_moves {
            return self.walk_moves(gathering, descents, board);
        }
        if self.nodes[node].in_flight > 0 {
            return self.collide(gathering, descents);
        }
        if !self.evaluate_leaf(gathering, board) {
            return Walk::Interrupted;
        }
        //the descents after the leaf's own find it waiting
        if descents == 1 {
            return Walk::Quiet;
        }
        if !self.may_start(gathering) {
            return Walk::Ended;
        }
        self.collide(gathering, descents - 1)
    }

    //a descent has ended without the network: it is one of the round's simulations, and the next descent is asked for anew
    fn finished_at_once(&mut self, gathering: &mut Gathering) {
        gathering.simulations += 1;
        gathering.started = false;
    }

    //`descents` descents in a row have ended on the path's last node, which already waits for the network. Each stays counted as
    //waiting along the path until the gathering call ends, so that the next descents turn elsewhere, for as many as the round's
    //collisions allow; the one after those ends the round and leaves no trace
    fn collide(&mut self, gathering: &mut Gathering, descents: u32) -> Walk {
        let held = descents.min(gathering.round.collisions - gathering.collided);
        //the first of them was counted when it was let start
        if held > 0 {
            self.add_in_flight(&gathering.path, &gathering.edges, held);
            gathering.collisions.push((gathering.path.clone(), gathering.edges.clone(), held));
            gathering.collided += held;
            gathering.started = false;
        }
        if held < descents { Walk::Ended } else { Walk::Quiet }
    }

    //`descents` descents in a row have come to the path's last node, which has moves and whose position is `board`. Each is one
    //of gather_by_descents' descents from here on: the node's selection, the move's node, the step into it, in that order. What
    //is saved is the way back down from the root between them.
    //While descents only wait (for the network, or as collisions), all that changes at a node from one descent to the next is
    //the count of those waiting at the move the last one took. So one look at the node's moves says how many descents in a row
    //take the same move (more_in_a_row): they go down together, and the node looks again for the move after them. Two things
    //break this, and the walk answers each as the descents would have met it:
    //- a descent is finished at once (a result by the rules or the tables, a cached answer, a proven node, a repeat, a move's
    //  first visit of a node with moves): its backup changes every node above it, so the walk goes back to the root
    //  (Interrupted) and the next descent starts there;
    //- a move takes a new mean as a descent passes it (take_mean): the node's own mean moves with it, which the next descent
    //  through the move above would take in its turn. So that descent goes down alone and the node above is told (Stirred):
    //  it looks again, and so on up, a level a descent
    fn walk_moves(&mut self, gathering: &mut Gathering, descents: u32, board: &mut Chess) -> Walk {
        let node = *gathering.path.last().expect("the root at least");
        let root_keys = gathering.root_keys;
        let mut left = descents;
        loop {
            if !gathering.started && !self.may_start(gathering) {
                return Walk::Ended;
            }
            if self.graph.is_some() && self.known_pass_due(node) {
                self.link_known_moves(node, board);
            }
            let halfmoves = board.halfmoves();
            let repeats = self.graph.is_some().then(|| Repeats::new(&self.keys, root_keys - 1, halfmoves));
            //one descent is select_edge's alone; several want to know how long its move stays the choice
            let (edge, selected, looked) = if left == 1 {
                let (edge, selected) = self.select_edge(node, &gathering.settings, repeats.as_ref());
                (edge, selected, None)
            } else {
                let (edge, selected, scan, rivals) = self.select_with_rivals(node, &gathering.settings, repeats.as_ref());
                (edge, selected, Some((scan, rivals)))
            };
            let (place, prior) = (edge - self.nodes[node].edges().start, self.priors[edge]);
            //a move that has its node already: what the step into it will find, and the descents that take the move in a row,
            //are read from this look before anything is written
            let known = (selected != NO_LINK).then(|| self.link_child(selected)).filter(|&child| child != NO_NODE);
            let ahead = known.map(|child| {
                let step = self.step_into(child as usize, selected, repeats.as_ref());
                let run = match (&looked, step) {
                    (Some((scan, rivals)), Step::Passing(false) | Step::Plain) => {
                        1 + self.more_in_a_row(scan, repeats.as_ref(), (place, prior, selected), *rivals, left - 1)
                    }
                    _ => 1,
                };
                (step, run)
            });
            //a descent that ends at the move's node without evaluating it (a stop above it, a proven node, a collision) needs
            //no position. For any other the move is played: on the node's own board by its last descent, on a copy while the
            //node has descents for other moves
            let ends_unplayed = match (ahead, known) {
                (Some((Step::Repeat | Step::FirstVisit, _)), _) => true,
                (_, Some(child)) => {
                    let child = &self.nodes[child as usize];
                    child.proof.is_some() || (!child.has_edges() && child.in_flight > 0)
                }
                _ => false,
            };
            let mut kept;
            let child_board = if ends_unplayed || left == 1 {
                &mut *board
            } else {
                kept = board.clone();
                &mut kept
            };
            if !ends_unplayed {
                let chess_move = self.moves[edge].to_move(child_board);
                child_board.play_unchecked(chess_move);
            }
            //a move without a node takes its position's repeat node if this descent comes to it as a repeat
            let repeat = known.is_none() && self.arrives_repeating(root_keys, halfmoves, child_board);
            let (child, link) = self.child_node(node, edge, selected, child_board, repeat);
            gathering.path.push(child);
            if self.graph.is_some() {
                gathering.edges.push(link as usize);
            }
            let (step, run) = ahead.unwrap_or_else(|| {
                //the move got its node in this descent: the next move without one is weighed from now on, so the rivals are
                //looked for again
                let repeats = self.graph.is_some().then(|| Repeats::new(&self.keys, root_keys - 1, halfmoves));
                let step = self.step_into(child, link, repeats.as_ref());
                let run = match (&looked, step) {
                    (Some((scan, _)), Step::Passing(false) | Step::Plain) => {
                        let rivals = self.rivals(node, scan, repeats.as_ref(), place);
                        1 + rivals.map_or(0, |rivals| self.more_in_a_row(scan, repeats.as_ref(), (place, prior, link), rivals, left - 1))
                    }
                    _ => 1,
                };
                (step, run)
            });
            match step {
                Step::Repeat | Step::FirstVisit => {
                    self.finished_at_once(gathering);
                    gathering.path.pop();
                    if matches!(step, Step::Repeat) {
                        self.back_up_repeat(&gathering.path, &gathering.edges, child, 1.0 - gathering.settings.draw);
                    } else {
                        self.back_up_means(&gathering.path, &gathering.edges, None, 0);
                    }
                    gathering.edges.pop();
                    return Walk::Interrupted;
                }
                Step::Passing(_) => {
                    self.take_mean(node, link, child);
                }
                Step::Plain => {}
            }
            self.keys.push(self.node_keys[child]);
            let walk = self.arrive(gathering, run, child_board);
            self.keys.pop();
            gathering.path.pop();
            if self.graph.is_some() {
                gathering.edges.pop();
            }
            match walk {
                Walk::Quiet => left -= run,
                Walk::Stirred(waiting) => left -= waiting,
                Walk::Interrupted | Walk::Ended => return walk,
            }
            //after a new mean the next descent's step into this node changes the node above: it is told
            if matches!(step, Step::Passing(true)) {
                return Walk::Stirred(descents - left);
            }
            if left == 0 {
                return Walk::Quiet;
            }
        }
    }

    //whether a descent that comes to `board`'s position from a node whose fifty-move count is `halfmoves` repeats a position of
    //its path (Repeats)
    fn arrives_repeating(&self, root_keys: usize, halfmoves: u32, board: &Chess) -> bool {
        let Some(_) = &self.graph else { return false };
        Repeats::new(&self.keys, root_keys - 1, halfmoves).repeats(position_key(board), halfmove_count(board.halfmoves()))
    }

    //whether the node is its position's repeat node (REPEATED)
    fn is_repeat_node(&self, node: usize) -> bool {
        self.graph.as_ref().is_some_and(|graph| graph.halfmoves[node] & REPEATED != 0)
    }

    //the backup of a descent that came by its last move (the last of `edges`, a move of the path's last node) to `child` as a
    //repeat of a position on its path: a draw for this path (`score`, for the side that made the move). If `child` is the
    //position's repeat node the draw is a visit of that node, and the move takes its mean as from any node. If the move holds
    //the position's ordinary node, which other paths search, that node is not touched: the visit is the move's alone
    //(repeat_at_move)
    fn back_up_repeat(&mut self, path: &[usize], edges: &[usize], child: usize, score: f64) {
        if self.is_repeat_node(child) {
            self.count_own_visit(child, score);
            return self.back_up_means(path, edges, None, 0);
        }
        let (&link, above) = edges.split_last().expect("the move that repeats");
        self.repeat_at_move(*path.last().expect("the move's node"), link as u32, score);
        self.back_up_means(path, above, None, 0);
    }

    //a visit of the node's move `link` that is the move's alone, at `score`: a repeat by a move that holds its position's
    //ordinary node. The move's mean is from now on that of all its visits, this one at `score` and those before at the mean
    //it held, until a descent passes it again and it takes its node's; the node takes the visit and the change, as in a
    //backup (back_up_means)
    fn repeat_at_move(&mut self, node: usize, link: u32, score: f64) {
        let link = self.current_link(node, link);
        let Slot { visits, mean: old, .. } = *self.slot(link);
        let mean = blended_mean(visits, old, score);
        let parent = &mut self.nodes[node];
        parent.visit_count += 1;
        parent.value_sum = match parent.proof {
            Some(proof) => f64::from(parent.visit_count) * proof.value,
            None => parent.value_sum + f64::from(visits + 1) * (1.0 - f64::from(mean)) - f64::from(visits) * (1.0 - f64::from(old)),
        };
        let slot = self.slot_mut(link);
        (slot.visits, slot.mean) = (visits + 1, mean);
        if visits == 0 {
            self.refresh_visited_policy(node);
        }
        self.make_solid_once_visited(node);
    }

    //what a descent's step from a node into its move's node `child` (the move's name `link`) finds, nothing written: `repeats`
    //are the path's, None without transpositions, where a descent only goes on
    fn step_into(&self, child: usize, link: u32, repeats: Option<&Repeats>) -> Step {
        let Some(repeats) = repeats else { return Step::Plain };
        //a repeat of this path's position, whatever the node is to other paths, or a node that knows more than its move
        if repeats.repeats(self.node_keys[child], self.graph.as_ref().expect("the graph").halfmoves[child]) {
            return Step::Repeat;
        }
        if !(self.nodes[child].has_edges() && self.nodes[child].proof.is_none()) {
            return Step::Plain;
        }
        if self.stops_at(link) {
            return Step::FirstVisit;
        }
        Step::Passing((self.nodes[child].mean_score() as f32).to_bits() != self.slot(link).mean.to_bits())
    }

    //gather_by_descents' end of a descent on the path's last node, which has no moves and nothing waiting at it: true if it now
    //waits for the network, false if it was finished at once (a game's result, a cached answer)
    fn evaluate_leaf(&mut self, gathering: &mut Gathering, board: &Chess) -> bool {
        let node = *gathering.path.last().expect("the root at least");
        let settings = gathering.settings;
        let mut legal_moves = board.legal_moves();
        let node_tables = gathering.tables.filter(|_| node != self.root && (!gathering.root_covered || board.halfmoves() == 0));
        //the root is searched whatever the rules say of it: Searches.start refuses only a mate or stalemate
        let game_over = if node == self.root { None } else { game_result(board, &self.keys, &legal_moves, settings.draw, node_tables) };
        //a repeat inside the search is a draw, but not a proven one: the game need not repeat (as in lc0)
        let (&leaf_key, path_keys) = self.keys[gathering.root_keys - 1..].split_last().expect("the root's key");
        //with transpositions a descent stops above a repeat, so a leaf is none; a repetition the rules count holds for every path
        let value = game_over.or_else(|| path_keys.contains(&leaf_key).then_some(settings.draw));
        gathering.simulations += 1;
        gathering.started = false;
        if let Some(value) = value {
            //the root is never proven: the rules and the tables never score it
            if let Some(result) = game_over
                && settings.certainty
                && node != self.root
            {
                //the result is for the side to move, the proof for the side that moved here; a win or loss with moves left
                //is the tables', after any mate
                let (outcome, plies) = if result == 0.0 {
                    (Outcome::Win, if legal_moves.is_empty() { 0 } else { TABLEBASE_PLIES })
                } else if result == 1.0 {
                    (Outcome::Loss, TABLEBASE_PLIES)
                } else {
                    (Outcome::Draw, 0)
                };
                self.prove(&gathering.path, Proof { outcome, value: 1.0 - result, plies });
            }
            self.back_up(&gathering.path, &gathering.edges, value, 0);
            if settings.certainty {
                self.propagate_proofs(&gathering.path);
                self.learn_proofs(&gathering.path, &gathering.edges);
            }
            return false;
        }
        sort_moves_in_python_order(board, &mut legal_moves);
        let moves = legal_moves;
        let check = position_identity(board).1;
        //a hash collision would give another number of moves
        match gathering.cache.and_then(|cache| cache.get(leaf_key, check)).filter(|answer| answer.priors.len() == moves.len()) {
            Some(answer) => {
                self.expand(node, &moves, answer.priors);
                self.back_up(&gathering.path, &gathering.edges, f64::from(answer.value), 0);
                false
            }
            None => {
                encode_board(board, gathering.boards);
                self.add_in_flight(&gathering.path, &gathering.edges, 1);
                let leaf = PendingLeaf {
                    path: gathering.path.clone(),
                    edges: gathering.edges.clone(),
                    key: leaf_key,
                    check,
                    moves,
                    turn: board.turn(),
                };
                self.round_leaves(gathering.round.id).push_back(leaf);
                gathering.gathered += 1;
                true
            }
        }
    }

    fn next_waiting(&mut self, round: u64) -> PendingLeaf {
        self.pending
            .iter_mut()
            .find(|(id, leaves)| *id == round && !leaves.is_empty())
            .and_then(|(_, leaves)| leaves.pop_front())
            .expect("a waiting simulation of the round")
    }

    //mcts.finish for the round's oldest waiting leaf; answer is the move logits, then the expected score. The cache keeps it sharpened
    pub fn finish_leaf(
        &mut self,
        round: u64,
        answer: impl Fn(usize) -> f32,
        answer_width: usize,
        move_ids: &MoveIds,
        cache: Option<&mut Cache>,
        settings: &SearchSettings,
    ) {
        let leaf = self.next_waiting(round);
        self.logits.clear();
        self.logits.extend(leaf.moves.iter().map(|&chess_move| answer(move_ids.id(chess_move, leaf.turn))));
        self.finish(leaf, answer(answer_width - 1), cache, settings);
    }

    //finish_leaf for the leaf's move logits and value, the logits in the order of its moves as a lean answer has them
    pub fn finish_leaf_in_order(
        &mut self,
        round: u64,
        logits: impl Iterator<Item = f32>,
        value: f32,
        cache: Option<&mut Cache>,
        settings: &SearchSettings,
    ) {
        let leaf = self.next_waiting(round);
        self.logits.clear();
        self.logits.extend(logits);
        assert_eq!(self.logits.len(), leaf.moves.len(), "a logit a move");
        self.finish(leaf, value, cache, settings);
    }

    //the leaf's expansion and backup, from the move logits in self.logits and the value
    fn finish(&mut self, leaf: PendingLeaf, value: f32, cache: Option<&mut Cache>, settings: &SearchSettings) {
        let (value, kept) = leaf_answer(&mut self.logits, value, settings);

        let node = *leaf.path.last().expect("the root at least");
        let priors = std::mem::take(&mut self.logits);
        self.expand(node, &leaf.moves, &priors);
        self.back_up(&leaf.path, &leaf.edges, f64::from(value), 1);
        if let Some(cache) = cache.filter(|_| kept) {
            cache.insert(leaf.key, leaf.check, &priors, value);
        }
        self.logits = priors;
    }

    //the node's moves and their priors, which come in the order of the moves, as edges in the order of by_prior, the priors stored
    fn expand(&mut self, node: usize, moves: &MoveList, priors: &[f32]) {
        let first_edge = self.moves.len();
        for (rank, key) in by_prior(priors, &mut [0; MOST_MOVES]).iter().enumerate() {
            let place = (key & 255) as usize;
            self.moves.push(PackedMove::new(moves[place]));
            self.priors.push(stored_prior(rank, priors[place]));
        }
        self.nodes[node].edges_at = (first_edge as u64) << 8 | (self.moves.len() - first_edge) as u64;
    }

    //the nodes of a waiting simulation's path that count it: all without transpositions, where selection reads the nodes' counts;
    //with them only the leaf it waits at, which the count marks as taken, as the path's moves count it
    fn in_flight_nodes<'p>(&self, path: &'p [usize]) -> &'p [usize] {
        if self.graph.is_some() { &path[path.len() - 1..] } else { path }
    }

    //`count` simulations wait along the path: at in_flight_nodes, and with transpositions at the moves between its nodes
    //(`edges`, their links)
    fn add_in_flight(&mut self, path: &[usize], edges: &[usize], count: u32) {
        for &node in self.in_flight_nodes(path) {
            self.nodes[node].in_flight += count;
        }
        let waiting = u16::try_from(count).expect("a move's waiting descents are counted in 16 bits");
        for (&node, &link) in path.iter().zip(edges) {
            let link = self.current_link(node, link as u32);
            self.slot_mut(link).pending += waiting;
        }
    }

    //add_in_flight undone, for the collisions a gathering call held
    fn take_off_in_flight(&mut self, path: &[usize], edges: &[usize], count: u32) {
        for &node in self.in_flight_nodes(path) {
            self.nodes[node].in_flight -= count;
        }
        for (&node, &link) in path.iter().zip(edges) {
            let link = self.current_link(node, link as u32);
            self.slot_mut(link).pending -= count as u16;
        }
    }

    //with transpositions the path's moves (`edges`, their links) learn their nodes' proofs, from the path's last node up as far
    //as the nodes are proven. A move learns so when a descent meets its node proven, or proves it. From then on it holds the
    //node's proven score, its parent's sum as if a descent had passed it (hold_mean): a node proven up the path, after the
    //backup went through the move to it, would else leave the move the mean of before, and a move to a proven loss is never
    //passed again (lc0 corrects the parents so when a node becomes terminal, its AdjustForTerminal). A move whose node is a
    //proven loss for the side that makes it holds that too, and selection passes it over without reading the node
    fn learn_proofs(&mut self, path: &[usize], edges: &[usize]) {
        for (depth, &link) in edges.iter().enumerate().rev() {
            let Some(proof) = self.nodes[path[depth + 1]].proof else { break };
            let link = self.current_link(path[depth], link as u32);
            self.hold_mean(path[depth], link, proof.value as f32);
            if proof.outcome == Outcome::Loss {
                self.slot_mut(link).lost = true;
            }
        }
    }

    //mcts.backup along the path, for a simulation that had in_flight visits waiting there. With transpositions `edges` names the moves
    //between the path's nodes (their links)
    fn back_up(&mut self, path: &[usize], edges: &[usize], value: f64, in_flight: u32) {
        if self.graph.is_some() {
            return self.back_up_means(path, edges, Some(value), in_flight);
        }
        let mut score = 1.0 - value;
        for (depth, &node) in path.iter().enumerate().rev() {
            //a node proven while the simulation waited for the network gives its proven score (as in lc0)
            if let Some(proof) = self.nodes[node].proof {
                score = proof.value;
            }
            self.nodes[node].visit_count += 1;
            self.nodes[node].in_flight -= in_flight;
            self.nodes[node].value_sum += score;
            if self.nodes[node].visit_count == SOLID_TREE_THRESHOLD {
                self.make_solid(node);
            }
            if self.nodes[node].visit_count == 1 && depth > 0 {
                self.refresh_visited_policy(path[depth - 1]);
            }
            score = 1.0 - score;
        }
    }

    //make_solid for a node of a tree with transpositions, whose hundredth visit may come before its moves (repeats that ended at
    //it): at the first visit from then on that finds it with moves
    fn make_solid_once_visited(&mut self, node: usize) {
        let state = &self.nodes[node];
        if state.visit_count >= SOLID_TREE_THRESHOLD && listed(state.children) && state.has_edges() {
            self.make_solid(node);
        }
    }

    //a visit that is the node's own: a simulation that ended at it, with its score for the side that moved into it
    fn count_own_visit(&mut self, node: usize, score: f64) {
        let score = self.nodes[node].proof.map_or(score, |proof| proof.value);
        self.nodes[node].visit_count += 1;
        self.nodes[node].value_sum += score;
        self.make_solid_once_visited(node);
    }

    //back_up with transpositions. The path's last node takes the simulation's value if it ended at that node (and not above a node it
    //stopped at); then, from the bottom up, each move of the path takes its node's new mean and counts the visit, and the node it
    //is a move of takes the change: the move's visits at its mean before go out of the node's sum and its visits at its mean now
    //come in. A node's sum is so its own visits' scores and, for each of its moves, the move's visits at the mean the move holds,
    //and a path just backed up holds its nodes' means exactly (lc0's dag search). If it waited for the network (`in_flight` 1),
    //its leaf and its path's moves count it no longer
    fn back_up_means(&mut self, path: &[usize], edges: &[usize], value: Option<f64>, in_flight: u32) {
        if let Some(value) = value {
            let leaf = *path.last().expect("the root at least");
            self.count_own_visit(leaf, 1.0 - value);
            self.nodes[leaf].in_flight -= in_flight;
        }
        for (depth, &node) in path.iter().enumerate().rev() {
            let Some(&link) = edges.get(depth) else { continue };
            let link = self.current_link(node, link as u32);
            let mean = self.nodes[self.link_child(link) as usize].mean_score() as f32;
            let Slot { visits, mean: old, .. } = *self.slot(link);
            let parent = &mut self.nodes[node];
            parent.visit_count += 1;
            //a node's score is for the side that moved into it: one less its move's
            parent.value_sum = match parent.proof {
                Some(proof) => f64::from(parent.visit_count) * proof.value,
                None => parent.value_sum + f64::from(visits + 1) * (1.0 - f64::from(mean)) - f64::from(visits) * (1.0 - f64::from(old)),
            };
            let slot = self.slot_mut(link);
            (slot.visits, slot.mean) = (visits + 1, mean);
            slot.pending -= in_flight as u16;
            if visits == 0 {
                self.refresh_visited_policy(node);
            }
            self.make_solid_once_visited(node);
        }
    }

    //proves the path's last node: its visits so far count the proven score instead of theirs, in its ancestors too (lc0's
    //AdjustForTerminal), alternating as a visit's score s goes to the node and 1 - s to the parent. With transpositions only the
    //node's own: its ancestors had only some of its visits, at scores of their own, and take the proven score with their next visits
    fn prove(&mut self, path: &[usize], proof: Proof) {
        let (&node, ancestors) = path.split_last().expect("a node to prove");
        let change = f64::from(self.nodes[node].visit_count) * proof.value - self.nodes[node].value_sum;
        self.nodes[node].value_sum += change;
        self.nodes[node].proof = Some(proof);
        if self.graph.is_some() {
            return;
        }
        for (distance, &ancestor) in ancestors.iter().rev().enumerate() {
            self.nodes[ancestor].value_sum += if distance % 2 == 0 { -change } else { change };
        }
    }

    fn propagate_proofs(&mut self, path: &[usize]) {
        for depth in (1..path.len().saturating_sub(1)).rev() {
            match self.proof_from_moves(path[depth]) {
                Some(proof) => self.prove(&path[..=depth], proof),
                None => break,
            }
        }
    }

    //an expanded node's result from its moves' proofs: lost for the side that moved into it if a move wins (the quickest), and otherwise
    //known once every move's result is, the best of them
    fn proof_from_moves(&self, node: usize) -> Option<Proof> {
        let moves = self.nodes[node].edges().len();
        if moves == 0 {
            return None;
        }
        let (mut best, mut proven): (Option<Proof>, usize) = (None, 0);
        for (_, link) in self.linked(node) {
            if let Some(proof) = self.nodes[self.link_child(link) as usize].proof {
                proven += 1;
                if best.is_none_or(|best| proof_rank(&proof) > proof_rank(&best)) {
                    best = Some(proof);
                }
            }
        }
        let all_proven = proven == moves;
        let best = best?;
        let outcome = match best.outcome {
            Outcome::Win => Outcome::Loss,
            _ if !all_proven => return None,
            Outcome::Draw => Outcome::Draw,
            Outcome::Loss => Outcome::Win,
        };
        Some(Proof { outcome, value: 1.0 - best.value, plies: best.plies + 1 })
    }

    pub fn root_decided(&self) -> bool {
        self.proof_from_moves(self.root).is_some()
    }

    //whether at most one of the root's moves is not a proven loss (it may be unproven); false before the root has moves
    pub fn one_move_left(&self) -> bool {
        self.root().has_edges() && self.root().edges().filter(|&edge| !self.proven_lost(self.root, edge)).take(2).count() < 2
    }

    //a kept tree under a new root (Searches' tree reuse; self-play keeps mcts.py's tree as it is): a leaf scored by a rule that held only
    //from the old root comes out of the tree, its visits taken off its ancestors, as lc0 drops a two-fold draw whose first position is no
    //longer in the search, or a tables' result the new root would not probe. Leaves below a proven node stay: no descent reaches them.
    //With transpositions nothing is taken out: that would miscount a node other paths share. What a new root changes there is a
    //node that the game has since made a draw (prove_the_games_third_times)
    pub fn drop_stale_leaves(&mut self, settings: &SearchSettings, tables: Option<&Tables>) {
        if self.graph.is_some() {
            self.prove_the_games_third_times(settings);
            return;
        }
        let root_covered = tables.is_some_and(|tables| tables.covers(&self.board));
        let mut stale = Vec::new();
        self.find_stale_leaves(&mut vec![self.root], &mut Vec::new(), settings, tables, root_covered, &mut stale);
        for path in stale {
            self.take_out(&path);
        }
    }

    //with transpositions a kept node may by now be its position's third time in the game, though the search that gave it moves came
    //to it by other moves, when the game had had the position once. No descent scores a node with moves again, so under a new root
    //every such node is proven the draw, as gather proves a leaf: the rules' draw comes before any proof the node had. Its parents
    //take the draw with their next visits, as after prove: a new root proves it as soon as the game has had the position twice,
    //while the node is still deep in the tree and few of their visits came through it. The position's nodes are those at the
    //fifty-move counts above the root's, among them nodes the root no longer reaches, which a later move may come to again
    fn prove_the_games_third_times(&mut self, settings: &SearchSettings) {
        let Some(graph) = &self.graph else { return };
        let halfmoves = self.board.halfmoves();
        //the position's ordinary nodes and its repeat nodes, which a descent that did not repeat may have given moves
        let counts = (halfmoves + 1..FIFTY_MOVE_PLIES).flat_map(|count| [count, count | u32::from(REPEATED)]);
        let nodes_of = |key| counts.clone().filter_map(move |count| graph.table.get(&graph_key(key, count)).copied());
        let thirds: Vec<u32> = one_short_of_threefold(&self.keys, halfmoves).into_iter().flat_map(nodes_of).collect();
        let was_lost = |node: &u32| self.nodes[*node as usize].proof.is_some_and(|proof| proof.outcome == Outcome::Loss);
        let no_longer_lost: Vec<u32> = thirds.iter().copied().filter(was_lost).collect();
        for node in thirds {
            self.prove(&[node as usize], Proof { outcome: Outcome::Draw, value: 1.0 - settings.draw, plies: 0 });
        }
        //the moves that hold one of those nodes as a proven loss are told otherwise: selection would never come to them again.
        //They are found by a look at every move, which a game seldom needs
        if !no_longer_lost.is_empty() {
            let slots = self.links.iter_mut().map(|link| &mut link.slot).chain(self.slots.iter_mut());
            for slot in slots.filter(|slot| slot.lost && no_longer_lost.contains(&slot.child)) {
                slot.lost = false;
            }
        }
    }

    //the paths to the stale leaves under the path's last node, which the line's moves (edges) reach from the root; self.keys has its keys
    fn find_stale_leaves(
        &mut self,
        path: &mut Vec<usize>,
        line: &mut Vec<usize>,
        settings: &SearchSettings,
        tables: Option<&Tables>,
        root_covered: bool,
        stale: &mut Vec<Vec<usize>>,
    ) {
        let node = *path.last().expect("the root at least");
        let edges = self.nodes[node].edges();
        if edges.is_empty() {
            if node != self.root && self.nodes[node].visit_count > 0 && self.is_stale(path, line, settings, tables, root_covered) {
                stale.push(path.clone());
            }
            return;
        }
        let children: Vec<(usize, u32)> = self.linked(node).map(|(place, link)| (place, self.link_child(link))).collect();
        for (place, child) in children {
            if self.nodes[child as usize].proof.is_some() {
                continue;
            }
            path.push(child as usize);
            line.push(edges.start + place);
            self.keys.push(self.node_keys[child as usize]);
            self.find_stale_leaves(path, line, settings, tables, root_covered, stale);
            self.keys.pop();
            line.pop();
            path.pop();
        }
    }

    //whether the leaf at the end of path, which the line's moves (edges) reach from the root, is no longer what gather scored it as;
    //self.keys ends with the path's keys
    fn is_stale(&self, path: &[usize], line: &[usize], settings: &SearchSettings, tables: Option<&Tables>, root_covered: bool) -> bool {
        let mut board = self.board.clone();
        for &edge in line {
            board.play_unchecked(self.moves[edge].to_move(&board));
        }
        let legal_moves = board.legal_moves();
        let node_tables = tables.filter(|_| !root_covered || board.halfmoves() == 0);
        let over = game_result(&board, &self.keys, &legal_moves, settings.draw, node_tables);
        let (&leaf_key, path_keys) = self.keys[self.keys.len() - path.len()..].split_last().expect("the leaf's key");
        over.is_none() && !path_keys.contains(&leaf_key)
    }

    //the leaves drop_stale_leaves may find stale once the root has moved further down, found before the moves are known (Searches'
    //advance): every leaf below the root with visits, no moves and no proof, each as the places of its line's moves among their nodes'
    //moves, which hold across compact. The walk runs on `threads` threads, each taking the next of split_for_walk's parts, their
    //candidates joined in the parts' order. None once abort is set; with transpositions none, as nothing is taken out
    pub fn stale_candidates(&self, threads: usize, abort: &AtomicBool) -> Option<Vec<Vec<u16>>> {
        if self.graph.is_some() {
            return (!abort.load(Ordering::Relaxed)).then(Vec::new);
        }
        let share = (self.root().visit_count / (threads * PARTS_A_THREAD).max(1) as u32).max(1);
        let mut parts = Vec::new();
        self.split_for_walk(self.root, &mut Vec::new(), share, &mut parts);
        let next = AtomicUsize::new(0);
        let walk = || {
            let (mut walked, mut looked) = (Vec::new(), 0);
            loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(part) = parts.get(index) else { return Some(walked) };
                let mut candidates = Vec::new();
                match part {
                    Part::Leaf(places) => candidates.push(places.clone()),
                    Part::Subtree(node, places) => {
                        if !self.find_candidates(*node, &mut places.clone(), &mut candidates, &mut looked, abort) {
                            return None;
                        }
                    }
                }
                walked.push((index, candidates));
            }
        };
        let walked: Vec<Option<_>> = std::thread::scope(|scope| {
            let workers: Vec<_> = (1..threads).map(|_| scope.spawn(walk)).collect();
            let mut walked = vec![walk()];
            walked.extend(workers.into_iter().map(|worker| worker.join().expect("a walk's thread")));
            walked
        });
        let mut walked: Vec<(usize, Vec<Vec<u16>>)> = walked.into_iter().collect::<Option<Vec<_>>>()?.into_iter().flatten().collect();
        walked.sort_unstable_by_key(|&(index, _)| index);
        Some(walked.into_iter().flat_map(|(_, candidates)| candidates).collect())
    }

    //the parts of the tree below node (its line's moves at `places`) in the walk's order: a subtree of at most `share` visits is one
    //part, a bigger one is split into its moves'; a candidate leaf met on the way is a part of its own
    fn split_for_walk(&self, node: usize, places: &mut Vec<u16>, share: u32, parts: &mut Vec<Part>) {
        if node != self.root && self.nodes[node].visit_count <= share {
            parts.push(Part::Subtree(node, places.clone()));
            return;
        }
        for (place, link) in self.linked(node) {
            places.push(place as u16);
            let child = self.link_child(link) as usize;
            if self.nodes[child].has_edges() {
                self.split_for_walk(child, places, share, parts);
            } else if self.nodes[child].visit_count > 0 && self.nodes[child].proof.is_none() {
                parts.push(Part::Leaf(places.clone()));
            }
            places.pop();
        }
    }

    fn find_candidates(
        &self,
        node: usize,
        places: &mut Vec<u16>,
        candidates: &mut Vec<Vec<u16>>,
        looked: &mut usize,
        abort: &AtomicBool,
    ) -> bool {
        *looked += 1;
        if aborted(*looked, Some(abort)) {
            return false;
        }
        for (place, link) in self.linked(node) {
            places.push(place as u16);
            let child = self.link_child(link) as usize;
            if self.nodes[child].has_edges() {
                if !self.find_candidates(child, places, candidates, looked, abort) {
                    return false;
                }
            } else if self.nodes[child].visit_count > 0 && self.nodes[child].proof.is_none() {
                candidates.push(places.clone());
            }
            places.pop();
        }
        true
    }

    //drop_stale_leaves from the candidates found at the root the moves at `line`'s places moved it down from: of those below the root,
    //the leaves its walk would find stale, taken out in its order
    pub fn drop_stale_candidates(&mut self, line: &[u16], candidates: &[Vec<u16>], settings: &SearchSettings, tables: Option<&Tables>) {
        if self.graph.is_some() {
            self.prove_the_games_third_times(settings);
            return;
        }
        let root_covered = tables.is_some_and(|tables| tables.covers(&self.board));
        let root_keys = self.keys.len();
        let mut stale = Vec::new();
        'candidates: for places in candidates.iter().filter(|places| places.len() > line.len() && places.starts_with(line)) {
            let (mut path, mut edges) = (vec![self.root], Vec::new());
            for &place in &places[line.len()..] {
                let parent = *path.last().expect("the root at least");
                let edge = self.nodes[parent].edges().start + usize::from(place);
                let child = self.child_index(parent, edge).expect("a candidate's moves have nodes");
                //the walk passes over a proven node and what is below it
                if self.nodes[child].proof.is_some() {
                    continue 'candidates;
                }
                path.push(child);
                edges.push(edge);
            }
            let leaf = *path.last().expect("a leaf below the root");
            if !self.nodes[leaf].has_edges() && self.nodes[leaf].visit_count > 0 {
                self.keys.extend(path[1..].iter().map(|&node| self.node_keys[node]));
                let found = self.is_stale(&path, &edges, settings, tables, root_covered);
                self.keys.truncate(root_keys);
                if found {
                    stale.push(path);
                }
            }
        }
        for path in stale {
            self.take_out(&path);
        }
    }

    //takes a leaf's visits out of the tree: a visit's score s went to the leaf, 1 - s to its parent and so on up
    fn take_out(&mut self, path: &[usize]) {
        let (&leaf, ancestors) = path.split_last().expect("a leaf below the root");
        let (visits, value_sum) = (self.nodes[leaf].visit_count, self.nodes[leaf].value_sum);
        for (distance, &ancestor) in ancestors.iter().rev().enumerate() {
            self.nodes[ancestor].visit_count -= visits;
            self.nodes[ancestor].value_sum -= if distance % 2 == 0 { f64::from(visits) - value_sum } else { value_sum };
        }
        self.nodes[leaf] = Node::new();
        self.refresh_visited_policy(*ancestors.last().expect("a leaf below the root"));
    }

    fn refresh_visited_policy(&mut self, node: usize) {
        //keeps python's summation order and compensation, including after noise on a reused root
        let first = self.nodes[node].edges().start;
        let visited = self.linked(node).filter(|&(_, link)| self.move_visits(link) > 0);
        self.nodes[node].visited_policy_sqrt = python_sum(visited.map(|(place, _)| self.prior(first + place))).sqrt();
    }

    //mcts.add_root_noise: dirichlet noise as gamma draws scaled to add up to 1, mixed in f64 as mcts.py mixes it
    pub fn add_root_noise(&mut self, random: &mut ChaCha8Rng, alpha: f64, share: f64) {
        let gamma = Gamma::new(alpha, 1.0).expect("a positive noise alpha");
        let edges = self.root().edges();
        let draws: Vec<f64> = edges.clone().map(|_| gamma.sample(random)).collect();
        let total: f64 = draws.iter().sum();
        self.noised_priors = edges.zip(draws).map(|(edge, draw)| (1.0 - share) * self.prior(edge) + share * (draw / total)).collect();
        self.refresh_visited_policy(self.root);
    }

    //mcts.most_visited_move: ties to the better mean score, then the prior, then the first. A proven win comes before every other move
    //(the quickest first) and a proven loss after (the slowest first), as in lc0
    pub fn most_visited_edge(&self, node: usize) -> usize {
        let preference = |edge: usize| {
            let link = self.link_of(node, edge);
            let visits = self.move_visits(link);
            let child = (link != NO_LINK).then(|| &self.nodes[self.link_child(link) as usize]);
            let mean_score = child.filter(|_| visits > 0).map_or(0.0, Node::mean_score);
            let proven = match child.and_then(|child| child.proof) {
                Some(proof) if proof.outcome != Outcome::Draw => proof_rank(&proof),
                _ => (Outcome::Draw, 0),
            };
            (proven, visits, mean_score, self.prior(edge))
        };
        let mut edges = self.nodes[node].edges();
        let mut best = edges.next().expect("a searched node has children");
        for edge in edges {
            if preference(edge) > preference(best) {
                best = edge;
            }
        }
        best
    }

    pub fn principal_variation(&self) -> Vec<usize> {
        let (mut line, mut node) = (Vec::new(), self.root);
        while self.nodes[node].has_edges() {
            let edge = self.most_visited_edge(node);
            if !line.is_empty() && self.visits(node, edge) == 0 {
                break;
            }
            line.push(edge);
            let Some(child) = self.child_index(node, edge) else { break };
            node = child;
        }
        line
    }

    //the root's edges, the most visited first and ties in their order
    pub fn edges_by_visits(&self) -> Vec<usize> {
        let mut edges: Vec<usize> = self.root().edges().collect();
        edges.sort_by(|&a, &b| self.visits(self.root, b).cmp(&self.visits(self.root, a)));
        edges
    }

    pub fn play(&mut self, edge: usize, keep_subtree: bool) {
        assert_eq!(self.pending(), 0, "a move is played once the search's leaves are back");
        if keep_subtree && self.child_index(self.root, edge).is_some() {
            self.move_root(&[edge]);
            self.compact(1, None);
        } else {
            self.board.play_unchecked(self.moves[edge].to_move(&self.board));
            self.keys.push(position_key(&self.board));
            (self.nodes, self.moves, self.priors) = (vec![Node::new()], Vec::new(), Vec::new());
            (self.links, self.slots) = (vec![UNLINKED], Vec::new());
            self.node_keys = vec![*self.keys.last().expect("the root's key")];
            self.noised_priors.clear();
            self.full = false;
            self.root = 0;
            if self.graph.is_some() {
                self.graph = Some(Graph::new(&self.board));
            }
        }
    }

    pub fn play_line(&mut self, line: &[usize]) {
        self.move_root(line);
        let old = self.compact(1, None);
        //the old tree is freed on a thread of its own, off the move's clock
        let _ = std::thread::Builder::new().spawn(move || drop(old));
    }

    //with transpositions, before a line is played from the root: the next compact keeps what this root reaches behind what the new
    //root does, where it would drop it. A move leaves the new root short of positions the game can still come to, by moves in
    //another order than the search took: their nodes stay in the table, and a move that comes to one finds it with its visits, as
    //it finds any node other paths made (lc0 keeps every node its table holds). They are kept for one move: the compact after
    //the next keeps the root held then, and what only this one reaches goes. A tree at HELD_SHARE of its memory limit keeps none
    pub fn hold_root(&mut self) {
        let root = self.root as u32;
        if let Some(graph) = &mut self.graph {
            graph.held = Some(root);
        }
    }

    //no root is held any more: one held for a compact that was stopped (its abort) would be kept by the next
    pub fn release_held(&mut self) {
        if let Some(graph) = &mut self.graph {
            graph.held = None;
        }
    }

    //whether compact keeps the held root's part: without a memory limit, and while the vectors' room is small beside one. The
    //copy takes no more room than the vectors have, so the next search has several times the tree left to grow in
    fn keeps_held(&self) -> bool {
        self.memory_limit == usize::MAX || self.allocated_bytes() <= self.memory_limit / HELD_SHARE
    }

    //plays a line of moves from the root (edges, each of the node the last one leads to) and makes the node it ends on the root where it
    //is; the rest stays in the vectors until compact. The new root's proof (a root is never proven) and the old root's noise are dropped
    pub fn move_root(&mut self, line: &[usize]) {
        assert_eq!(self.pending(), 0, "a move is played once the search's leaves are back");
        for &edge in line {
            let child = self.child_index(self.root, edge).expect("a line through the tree's nodes");
            self.board.play_unchecked(self.moves[edge].to_move(&self.board));
            self.keys.push(position_key(&self.board));
            self.root = child;
        }
        if !line.is_empty() {
            self.nodes[self.root].proof = None;
            self.noised_priors.clear();
            self.full = false;
        }
    }

    //the root's part of the tree copied out of the rest (left there by move_root) as a tree of its own, in breadth-first order. Its proofs
    //still hold: they come from the game's end by its rules or the tables, which a new root leaves as it was. On more than one thread the
    //order is found a level at a time, then each stretch of it is copied into its own part of the new vectors: the same tree. Returns the
    //old vectors to free, or None once abort is set (the tree then left as it was)
    pub fn compact(&mut self, threads: usize, abort: Option<&AtomicBool>) -> Option<Vectors> {
        if self.graph.is_some() {
            return self.compact_graph(abort);
        }
        if threads <= 1 {
            return self.compact_on_one_thread(abort);
        }
        let tree: &Tree = self;
        //the kept nodes in breadth-first order (their numbers in the new tree), and of each its moves with a node and its moves
        let (mut order, mut counts) = (vec![tree.root as u32], Vec::new());
        let mut level = 0..1;
        while !level.is_empty() {
            let chunks: Vec<&[u32]> = order[level.clone()].chunks(chunk_size(level.len(), threads)).collect();
            let found = each_in_parallel(&chunks, |chunk| tree.next_level(chunk, abort));
            let found: Vec<Level> = found.into_iter().collect::<Option<_>>()?;
            for (next, chunk_counts) in found {
                order.extend(next);
                counts.extend(chunk_counts);
            }
            level = level.end..order.len();
        }

        //the order in stretches, one a thread, each with its edges, links and slots and where they and its children's numbers start. A node
        //with SOLID_TREE_THRESHOLD visits gets a slot a move, any other a link a move with a node
        let size = chunk_size(order.len(), threads);
        let positions: Vec<Range<usize>> = (0..order.len()).step_by(size).map(|start| start..(start + size).min(order.len())).collect();
        let solid = |position: usize| tree.nodes[order[position] as usize].solid_in_a_copy();
        let (mut first_edge, mut first_child, mut first_link, mut first_slot) = (0, 1, 1, 0);
        let starts: Vec<[usize; 7]> = positions
            .iter()
            .map(|positions| {
                let (mut edges, mut with_node, mut links, mut slots) = (0, 0, 0, 0);
                for position in positions.clone() {
                    let (node_with_node, node_edges) = (usize::from(counts[position].0), usize::from(counts[position].1));
                    edges += node_edges;
                    with_node += node_with_node;
                    if solid(position) {
                        slots += node_edges;
                    } else {
                        links += node_with_node;
                    }
                }
                let start = [edges, links, slots, first_edge, first_child, first_link, first_slot];
                (first_edge, first_child, first_link, first_slot) =
                    (first_edge + edges, first_child + with_node, first_link + links, first_slot + slots);
                start
            })
            .collect();

        //room for the whole tree, so the copy never regrows; unwritten room takes no memory
        let (node_room, edge_room) = (tree.nodes.len(), tree.moves.len());
        let (mut nodes, mut node_keys) = (Vec::with_capacity(node_room), Vec::with_capacity(node_room));
        let (mut moves, mut priors) = (Vec::with_capacity(edge_room), Vec::with_capacity(edge_room));
        let (mut links, mut slots) = (Vec::with_capacity(first_link), Vec::with_capacity(first_slot));
        links.push(UNLINKED);
        {
            let mut nodes_left = &mut nodes.spare_capacity_mut()[..order.len()];
            let mut keys_left = &mut node_keys.spare_capacity_mut()[..order.len()];
            let mut moves_left = &mut moves.spare_capacity_mut()[..first_edge];
            let mut priors_left = &mut priors.spare_capacity_mut()[..first_edge];
            let mut links_left = &mut links.spare_capacity_mut()[..first_link - 1];
            let mut slots_left = &mut slots.spare_capacity_mut()[..first_slot];
            let mut stretches = Vec::with_capacity(positions.len());
            for (positions, &[edges, link_count, slot_count, first_edge, first_child, first_link, first_slot]) in
                positions.iter().zip(&starts)
            {
                let (nodes, node_keys, moves, priors, links, slots);
                (nodes, nodes_left) = std::mem::take(&mut nodes_left).split_at_mut(positions.len());
                (node_keys, keys_left) = std::mem::take(&mut keys_left).split_at_mut(positions.len());
                (moves, moves_left) = std::mem::take(&mut moves_left).split_at_mut(edges);
                (priors, priors_left) = std::mem::take(&mut priors_left).split_at_mut(edges);
                (links, links_left) = std::mem::take(&mut links_left).split_at_mut(link_count);
                (slots, slots_left) = std::mem::take(&mut slots_left).split_at_mut(slot_count);
                stretches.push(Stretch {
                    positions: positions.clone(),
                    first_edge,
                    first_child,
                    first_link,
                    first_slot,
                    nodes,
                    node_keys,
                    moves,
                    priors,
                    links,
                    slots,
                });
            }
            let order = &order;
            let copied = match stretches.len() {
                1 => tree.copy_stretch(stretches.pop().expect("a stretch"), order, abort),
                _ => std::thread::scope(|scope| {
                    let workers: Vec<_> =
                        stretches.into_iter().map(|stretch| scope.spawn(move || tree.copy_stretch(stretch, order, abort))).collect();
                    //the scope joins any thread a failed copy leaves running
                    workers.into_iter().all(|worker| worker.join().expect("a thread of the copy"))
                }),
            };
            if !copied {
                return None;
            }
        }
        //SAFETY: the stretches split the first order.len() nodes, first_edge edges, the links after link 0 and the slots between them, and
        //each wrote all of its own
        unsafe {
            nodes.set_len(order.len());
            node_keys.set_len(order.len());
            moves.set_len(first_edge);
            priors.set_len(first_edge);
            links.set_len(first_link);
            slots.set_len(first_slot);
        }
        self.root = 0;
        Some(self.replace_vectors(nodes, node_keys, moves, priors, links, slots))
    }

    fn replace_vectors(
        &mut self,
        nodes: Vec<Node>,
        node_keys: Vec<u64>,
        moves: Vec<PackedMove>,
        priors: Vec<f32>,
        links: Vec<Link>,
        slots: Vec<Slot>,
    ) -> Vectors {
        (
            std::mem::replace(&mut self.nodes, nodes),
            std::mem::replace(&mut self.node_keys, node_keys),
            std::mem::replace(&mut self.moves, moves),
            std::mem::replace(&mut self.priors, priors),
            std::mem::replace(&mut self.links, links),
            std::mem::replace(&mut self.slots, slots),
        )
    }

    fn next_level(&self, chunk: &[u32], abort: Option<&AtomicBool>) -> Option<Level> {
        let (mut next, mut counts) = (Vec::new(), Vec::with_capacity(chunk.len()));
        for (index, &node) in chunk.iter().enumerate() {
            if aborted(index, abort) {
                return None;
            }
            let before = next.len();
            next.extend(self.linked(node as usize).map(|(_, link)| self.link_child(link)));
            counts.push(((next.len() - before) as u8, self.nodes[node as usize].edges().len() as u8));
        }
        Some((next, counts))
    }

    fn compact_on_one_thread(&mut self, abort: Option<&AtomicBool>) -> Option<Vectors> {
        let (node_room, edge_room) = (self.nodes.len(), self.moves.len());
        let (mut nodes, mut node_keys, mut old_of) =
            (Vec::with_capacity(node_room), Vec::with_capacity(node_room), Vec::with_capacity(node_room));
        nodes.push(Node { proof: None, ..self.nodes[self.root] });
        node_keys.push(self.node_keys[self.root]);
        old_of.push(self.root);
        let (mut moves, mut priors) = (Vec::with_capacity(edge_room), Vec::with_capacity(edge_room));
        let (mut links, mut slots) = (Vec::with_capacity(self.links.len()), Vec::with_capacity(self.slots.len()));
        links.push(UNLINKED);
        let mut children = Vec::new();
        let mut index = 0;
        while index < nodes.len() {
            if aborted(index, abort) {
                return None;
            }
            let old = old_of[index];
            let edges = self.nodes[old].edges();
            nodes[index].set_edges(moves.len(), edges.len());
            moves.extend_from_slice(&self.moves[edges.clone()]);
            priors.extend_from_slice(&self.priors[edges]);
            children.clear();
            for (place, link) in self.linked(old) {
                let child = self.link_child(link) as usize;
                children.push((place, Slot { child: nodes.len() as u32, ..*self.slot(link) }));
                nodes.push(self.nodes[child]);
                node_keys.push(self.node_keys[child]);
                old_of.push(child);
            }
            let solid = self.nodes[old].solid_in_a_copy();
            link_up(&mut nodes[index], &mut links, &mut slots, solid, children.iter().copied());
            index += 1;
        }
        self.root = 0;
        Some(self.replace_vectors(nodes, node_keys, moves, priors, links, slots))
    }

    //a node that several moves lead to is copied once, at the first, and each move is given its new number and its own visits.
    //What a held root reaches (hold_root) and the root does not is copied behind the root's part, whole: a kept node's moves
    //lead to kept nodes, so its sum is still its own scores and its moves'
    fn compact_graph(&mut self, abort: Option<&AtomicBool>) -> Option<Vectors> {
        let graph = self.graph.as_ref().expect("the graph");
        let mut held = graph.held.filter(|_| self.keeps_held()).map(|held| held as usize);
        let (node_room, edge_room) = (self.nodes.len(), self.moves.len());
        let mut copied_as = vec![NO_NODE; node_room];
        let mut order = vec![self.root];
        copied_as[self.root] = 0;
        let mut nodes = Vec::with_capacity(node_room);
        let mut node_keys = Vec::with_capacity(node_room);
        let mut halfmoves = Vec::with_capacity(node_room);
        let mut checks = Vec::with_capacity(node_room);
        let (mut moves, mut priors) = (Vec::with_capacity(edge_room), Vec::with_capacity(edge_room));
        let (mut links, mut slots) = (Vec::with_capacity(self.links.len()), Vec::with_capacity(self.slots.len()));
        links.push(UNLINKED);
        let mut children = Vec::new();
        let mut index = 0;
        loop {
            if index == order.len() {
                //the root's part is copied: the held root's follows
                let Some(held) = held.take().filter(|&held| copied_as[held] == NO_NODE) else { break };
                copied_as[held] = order.len() as u32;
                order.push(held);
            }
            if aborted(index, abort) {
                return None;
            }
            let old = order[index];
            let mut node = self.nodes[old];
            if index == 0 {
                node.proof = None;
            }
            let edges = node.edges();
            node.set_edges(moves.len(), edges.len());
            node_keys.push(self.node_keys[old]);
            halfmoves.push(graph.halfmoves[old]);
            checks.push(graph.checks[old]);
            moves.extend_from_slice(&self.moves[edges.clone()]);
            priors.extend_from_slice(&self.priors[edges]);
            children.clear();
            for (place, link) in self.linked(old) {
                let child = self.link_child(link) as usize;
                if copied_as[child] == NO_NODE {
                    copied_as[child] = order.len() as u32;
                    order.push(child);
                }
                children.push((place, Slot { child: copied_as[child], ..*self.slot(link) }));
            }
            let solid = node.solid_in_a_copy();
            link_up(&mut node, &mut links, &mut slots, solid, children.iter().copied());
            nodes.push(node);
            index += 1;
        }
        let mut table = KeyMap::default();
        table.reserve(nodes.len());
        for (node, (&key, &count)) in node_keys.iter().zip(&halfmoves).enumerate() {
            //a search that starts meanwhile does not wait for the table either, which a held root's part makes longer
            if aborted(node, abort) {
                return None;
            }
            table.entry(graph_key(key, u32::from(count))).or_insert(node as u32);
        }
        self.graph = Some(Graph { table, halfmoves, checks, held: None });
        self.root = 0;
        Some(self.replace_vectors(nodes, node_keys, moves, priors, links, slots))
    }

    //copies a stretch, numbering the moves' nodes as the order has them; false once abort is set
    fn copy_stretch(&self, stretch: Stretch, order: &[u32], abort: Option<&AtomicBool>) -> bool {
        let (mut edge, mut child) = (stretch.first_edge, stretch.first_child);
        let (mut link, mut slot) = (stretch.first_link, stretch.first_slot);
        for (copied, position) in stretch.positions.clone().enumerate() {
            if aborted(copied, abort) {
                return false;
            }
            let old = order[position] as usize;
            let mut node = self.nodes[old];
            if position == 0 {
                node.proof = None;
            }
            let edges = node.edges();
            node.set_edges(edge, edges.len());
            for old_edge in edges.clone() {
                let at = edge - stretch.first_edge;
                stretch.moves[at].write(self.moves[old_edge]);
                stretch.priors[at].write(self.priors[old_edge]);
                edge += 1;
            }
            if node.solid_in_a_copy() {
                let first = slot;
                for at in first..first + edges.len() {
                    stretch.slots[at - stretch.first_slot].write(UNVISITED_SLOT);
                }
                for (place, old_link) in self.linked(old) {
                    stretch.slots[first + place - stretch.first_slot].write(Slot { child: child as u32, ..*self.slot(old_link) });
                    child += 1;
                }
                node.children = first as u32 | SOLID;
                slot += edges.len();
            } else {
                node.children = NO_LINK;
                let mut previous = None;
                for (place, old_link) in self.linked(old) {
                    if previous.is_none() {
                        node.children = link as u32;
                    }
                    let next = Link { slot: Slot { child: child as u32, ..*self.slot(old_link) }, next: NO_LINK, place: place as u32 };
                    if let Some((at, mut written)) = previous.replace((link, next)) {
                        written.next = link as u32;
                        stretch.links[at - stretch.first_link].write(written);
                    }
                    child += 1;
                    link += 1;
                }
                if let Some((at, last)) = previous {
                    stretch.links[at - stretch.first_link].write(last);
                }
            }
            stretch.nodes[position - stretch.positions.start].write(node);
            stretch.node_keys[position - stretch.positions.start].write(self.node_keys[old]);
        }
        true
    }
}

//the mean of a move's `visits` visits at `old` and one more at `score` (Tree::repeat_at_move), as a move holds one
pub fn blended_mean(visits: u32, old: f32, score: f64) -> f32 {
    if visits == 0 {
        return score as f32;
    }
    ((f64::from(visits) * f64::from(old) + score) / f64::from(visits + 1)) as f32
}

//adds a node's moves with a node, as (place, slot), to the links or slots of a tree being made
fn link_up(node: &mut Node, links: &mut Vec<Link>, slots: &mut Vec<Slot>, solid: bool, children: impl Iterator<Item = (usize, Slot)>) {
    if solid {
        let first = slots.len();
        slots.resize(first + node.edges().len(), UNVISITED_SLOT);
        for (place, slot) in children {
            slots[first + place] = slot;
        }
        node.children = first as u32 | SOLID;
        return;
    }
    node.children = NO_LINK;
    for (place, slot) in children {
        let link = links.len() as u32;
        if node.children == NO_LINK {
            node.children = link;
        } else {
            links[link as usize - 1].next = link;
        }
        links.push(Link { slot, next: NO_LINK, place: place as u32 });
    }
}

pub struct TreeLinked<'a> {
    links: &'a [Link],
    children: u32,
    at: u32, //a list's next link, a solid node's next place
    solid: &'a [Slot],
}

impl Iterator for TreeLinked<'_> {
    type Item = (usize, u32);

    fn next(&mut self) -> Option<(usize, u32)> {
        if listed(self.children) {
            if self.at == NO_LINK {
                return None;
            }
            let link = self.at;
            self.at = self.links[link as usize].next;
            return Some((self.links[link as usize].place as usize, link));
        }
        while let Some(slot) = self.solid.get(self.at as usize) {
            let place = self.at;
            self.at += 1;
            if slot.child != NO_NODE {
                return Some((place as usize, self.children + place));
            }
        }
        None
    }
}

//a descent's step from a node into its move's node (Tree::step_into)
#[derive(Clone, Copy)]
enum Step {
    //the move's node repeats a position of the path: the descent ends above it, a visit of the node at a draw's score
    Repeat,
    //the move's first visit of a node that has moves: the descent ends above it, the move taking the node's mean
    FirstVisit,
    //the move takes its node's mean in passing (take_mean) and the descent goes on; whether the mean is a new one
    Passing(bool),
    //the descent goes on to the node: one without moves or proven, or any node without transpositions
    Plain,
}

//how a walk left the descents it was given (Tree::walk_moves)
enum Walk {
    //all of them wait, for the network or as collisions: above them only the counts of those waiting have changed
    Quiet,
    //so many of them wait, and a move on their way took a new mean in passing: the node above looks again before the next
    Stirred(u32),
    //one was finished at once: every node above has new numbers, and the next descent starts at the root
    Interrupted,
    //the round has what it may gather
    Ended,
}

//a gathering call's state (Tree::gather)
struct Gathering<'a> {
    round: Round,
    settings: SearchSettings,
    tables: Option<&'a Tables>,
    cache: Option<&'a Cache>,
    boards: &'a mut Vec<u8>,
    root_keys: usize,
    //the tables finish the nodes they cover below the root; below a root they cover (a size with no dtz tables) only those right
    //after a capture or pawn move, as lc0 probes: the tables' result starts the fifty move count there
    root_covered: bool,
    //the walk's place: the nodes from the root, and with transpositions the links between them
    path: Vec<usize>,
    edges: Vec<usize>,
    gathered: u32,
    simulations: u32,
    //the descents that ended on a leaf already waiting, by path, links and number, and their number in all
    collisions: Vec<(Vec<usize>, Vec<usize>, u32)>,
    collided: u32,
    //whether the descent now on its way was let start (may_start)
    started: bool,
}

struct Scan {
    c_puct: f64,
    sqrt_children_visits: f64,
    first_play_urgency: f64,
    noised: bool,
    transpositions: bool,
    draw: f64,
}

//a chunk's next level: the nodes its moves lead to, and of each node in the chunk (its moves with a node, its moves)
type Level = (Vec<u32>, Vec<(u8, u8)>);

//one thread's stretch of compact's order: where its edges, links, slots and children's numbers start, and its parts of the new vectors
struct Stretch<'a> {
    positions: Range<usize>,
    first_edge: usize,
    first_child: usize,
    first_link: usize,
    first_slot: usize,
    nodes: &'a mut [MaybeUninit<Node>],
    node_keys: &'a mut [MaybeUninit<u64>],
    moves: &'a mut [MaybeUninit<PackedMove>],
    priors: &'a mut [MaybeUninit<f32>],
    links: &'a mut [MaybeUninit<Link>],
    slots: &'a mut [MaybeUninit<Slot>],
}

fn chunk_size(items: usize, threads: usize) -> usize {
    if items < PARALLEL_ITEMS { items.max(1) } else { items.div_ceil(threads.max(1)) }
}

//f of each item, in order, on a scoped thread each but the first; items is not empty
fn each_in_parallel<T: Sync, R: Send>(items: &[T], f: impl Fn(&T) -> R + Sync) -> Vec<R> {
    std::thread::scope(|scope| {
        let workers: Vec<_> = items[1..].iter().map(|item| scope.spawn(|| f(item))).collect();
        let mut done = vec![f(&items[0])];
        done.extend(workers.into_iter().map(|worker| worker.join().expect("a thread of the copy")));
        done
    })
}

mod shared;
pub use shared::{SharedCache, SharedTree, Together};

#[cfg(test)]
mod tests;
