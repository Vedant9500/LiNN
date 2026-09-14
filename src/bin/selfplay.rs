//! Self-play and gates: the net plays itself or a mode-matched opponent.
//!
//! Usage: `selfplay <net.bin> [games=1] [out.pgn] [--temp=0.5] [--seed=1]`
//!   `[--sims=0] [--server=127.0.0.1:9876] [--wmode=search|oneply]`
//!   `[--bmode=...] [--workers=8] [--greedy-after=20] [--book=on|off]`
//! Modes default from --sims (0 → one-ply, N → search). Mixed modes run a
//! gate with switched sides: games pair up (2k, 2k+1) on the SAME book
//! opening with colors reversed (CCRL/TCEC practice — never grind startpos).
//! Book = 26 ECO lines played verbatim from move 1 (full PGN, true history).
//! AZ-style temperature: sample while plies < greedy-after, argmax after.
//! Games run on a scoped thread pool (--workers); the GPU server batches
//! across workers. Every move comes from the legal list: PGN legal by
//! construction.

use cozy_chess::{Color, Move};
use linn::{net, openings, policy, search, GameOutcome, HistoryBoard};
use std::collections::BTreeMap;
use std::sync::mpsc;

struct Spec {
    no: u64,
    seed: u64,
    wsearch: bool,
    bsearch: bool,
    opening: Option<usize>, // None = startpos
    white_name: String,
    black_name: String,
}

struct Done {
    no: u64,
    pgn: String,
    res: String,
    wsearch: bool,
    bsearch: bool,
}

/// One move for the side to move: search (visits) or one-ply (policy).
#[allow(clippy::too_many_arguments)]
fn choose_move(
    board: &cozy_chess::Board,
    nn: &net::Nano,
    searcher: Option<&mut search::Searcher<search::ServerEval>>,
    use_search: bool,
    rng: &mut policy::XorShift64,
    temp: f32,
    greedy_after: u32,
    plies: u32,
    sims: usize,
) -> Move {
    let mut legal = Vec::with_capacity(32);
    board.generate_moves(|pm| {
        legal.extend(pm);
        false
    });
    // Sample early (variety), greedy after (strength).
    let t = if plies < greedy_after { temp } else { 0.0 };
    if use_search {
        let dist = searcher.expect("search side needs server").run(board, sims);
        let i = if t <= 0.0 {
            dist.iter().enumerate().max_by_key(|&(_, &(_, n))| n).map(|(i, _)| i).unwrap()
        } else {
            let weights: Vec<f32> =
                dist.iter().map(|&(_, n)| (n as f32).powf(1.0 / t)).collect();
            let sum: f32 = weights.iter().sum();
            let norm: Vec<f32> = weights.iter().map(|&w| w / sum).collect();
            policy::sample_index(&norm, rng)
        };
        return dist[i].0;
    }
    let black_stm = board.side_to_move() == Color::Black;
    let out = nn.forward(&net::encode_planes(board));
    let mut logits = net::legal_logits(&out, black_stm, board, &legal);
    let i = if t <= 0.0 {
        policy::argmax_index(&logits)
    } else {
        for l in &mut logits {
            *l /= t;
        }
        policy::sample_index(&policy::softmax_over_legal(&logits), rng)
    };
    legal[i]
}

fn result_str(o: &GameOutcome) -> String {
    match o {
        GameOutcome::WhiteWins => "1-0".to_string(),
        GameOutcome::BlackWins => "0-1".to_string(),
        GameOutcome::Draw(_) => "1/2-1/2".to_string(),
        GameOutcome::Ongoing => "*".to_string(),
    }
}

fn to_pgn(game_no: u64, white: &str, black: &str, opening: &str, sans: &[String], result: &str) -> String {
    let mut s = String::new();
    s.push_str(&format!("[Event \"LiNN {opening} {game_no}\"]\n"));
    s.push_str("[Site \"Local\"]\n");
    s.push_str("[Date \"2026.09.15\"]\n");
    s.push_str(&format!("[White \"{white}\"]\n"));
    s.push_str(&format!("[Black \"{black}\"]\n"));
    s.push_str(&format!("[Result \"{result}\"]\n\n"));
    for (i, san) in sans.iter().enumerate() {
        if i % 2 == 0 {
            s.push_str(&format!("{}. ", i / 2 + 1));
        }
        s.push_str(san);
        s.push(' ');
    }
    s.push_str(result);
    s.push_str("\n\n");
    s
}

#[allow(clippy::too_many_arguments)]
fn play_one(
    nn: &net::Nano,
    server: &str,
    spec: &Spec,
    temp: f32,
    greedy_after: u32,
    sims: usize,
    max_plies: u32,
) -> Done {
    let mut h = HistoryBoard::startpos();
    let mut rng = policy::XorShift64::new(spec.seed);
    let mut sans: Vec<String> = Vec::new();
    // Book moves verbatim (full movetext, true repetition history).
    let opening_name = match spec.opening {
        Some(oi) => {
            let (name, moves) = openings::OPENINGS[oi % openings::OPENINGS.len()];
            for u in moves {
                let mv = openings::book_move(h.board(), u);
                sans.push(cozy_chess::util::display_san_move(h.board(), mv).to_string());
                h.play(mv);
            }
            name.to_string()
        }
        None => "startpos".to_string(),
    };
    // One searcher per game (fresh tree per game bounds the arena); it
    // advances along every played move (tree reuse within the game).
    // NOTE: constructed lazily below only when a search side exists, so
    // one-ply-only games never touch the server.
    let mut searcher = (spec.wsearch || spec.bsearch).then(|| {
        let eval = search::ServerEval::connect(server).expect("eval server");
        search::Searcher::new(
            eval,
            search::SearchOptions {
                sims,
                c_puct: 1.5,
                dirichlet_alpha: 0.0, // strength mode; datagen enables noise
                dirichlet_eps: 0.0,
                seed: spec.seed,
            },
        )
    });
    for _ in sans.len() as u32..max_plies {
        match h.outcome() {
            GameOutcome::Ongoing => {}
            o => {
                return Done {
                    no: spec.no,
                    pgn: to_pgn(
                        spec.no,
                        &spec.white_name,
                        &spec.black_name,
                        &opening_name,
                        &sans,
                        &result_str(&o),
                    ),
                    res: result_str(&o),
                    wsearch: spec.wsearch,
                    bsearch: spec.bsearch,
                };
            }
        }
        let use_search = if h.board().side_to_move() == Color::White {
            spec.wsearch
        } else {
            spec.bsearch
        };
        let plies = sans.len() as u32;
        let mv = choose_move(
            h.board(),
            nn,
            searcher.as_mut(),
            use_search,
            &mut rng,
            temp,
            greedy_after,
            plies,
            sims,
        );
        sans.push(cozy_chess::util::display_san_move(h.board(), mv).to_string());
        h.play(mv);
        if let Some(s) = searcher.as_mut() {
            s.play_move(mv); // advance the shared tree along the real game
        }
    }
    Done {
        no: spec.no,
        pgn: to_pgn(spec.no, &spec.white_name, &spec.black_name, &opening_name, &sans, "1/2-1/2"),
        res: "1/2-1/2".to_string(),
        wsearch: spec.wsearch,
        bsearch: spec.bsearch,
    }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: selfplay <net.bin> [games] [out.pgn] [--temp=0.5] [--seed=1] [--sims=0] [--server=..] [--wmode=..] [--bmode=..] [--workers=8] [--greedy-after=20] [--book=on|off]");
        std::process::exit(2);
    }
    let path = args[1].clone();
    let mut temp = 0.5f32;
    let mut seed0 = 1u64;
    let mut sims = 0usize;
    let mut server = "127.0.0.1:9876".to_string();
    let mut wmode = String::new();
    let mut bmode = String::new();
    let mut workers = 0usize;
    let mut greedy_after = u32::MAX;
    let mut book = true;
    let mut pos: Vec<String> = Vec::new();
    for a in &args[2..] {
        if let Some(v) = a.strip_prefix("--temp=") {
            temp = v.parse().expect("bad temp");
        } else if let Some(v) = a.strip_prefix("--seed=") {
            seed0 = v.parse().expect("bad seed");
        } else if let Some(v) = a.strip_prefix("--sims=") {
            sims = v.parse().expect("bad sims");
        } else if let Some(v) = a.strip_prefix("--server=") {
            server = v.to_string();
        } else if let Some(v) = a.strip_prefix("--wmode=") {
            wmode = v.to_string();
        } else if let Some(v) = a.strip_prefix("--bmode=") {
            bmode = v.to_string();
        } else if let Some(v) = a.strip_prefix("--workers=") {
            workers = v.parse().expect("bad workers");
        } else if let Some(v) = a.strip_prefix("--greedy-after=") {
            greedy_after = v.parse().expect("bad greedy-after");
        } else if let Some(v) = a.strip_prefix("--book=") {
            book = v != "off";
        } else {
            pos.push(a.clone());
        }
    }
    let strong = sims > 0;
    if wmode.is_empty() {
        wmode = if strong { "search".to_string() } else { "oneply".to_string() };
    }
    if bmode.is_empty() {
        bmode = if strong { "search".to_string() } else { "oneply".to_string() };
    }
    for m in [&wmode, &bmode] {
        assert!(m == "search" || m == "oneply", "mode must be search|oneply");
    }
    if workers == 0 {
        workers = std::thread::available_parallelism().map(|n| n.get().min(8)).unwrap_or(4);
    }
    let games: u64 = pos.first().and_then(|s| s.parse().ok()).unwrap_or(1);
    let outp = pos.get(1).cloned().unwrap_or_else(|| "selfplay.pgn".to_string());
    let net_name = std::path::Path::new(&path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("linn")
        .to_string();
    let tag = |search_side: bool| {
        if search_side {
            format!("{net_name}+s{sims}")
        } else {
            net_name.clone()
        }
    };
    // Specs: pairs share an opening, colors alternate (switched sides).
    let n_open = if book { openings::OPENINGS.len() as u64 } else { 0 };
    let specs: Vec<Spec> = (0..games)
        .map(|g| {
            let swap = g % 2 == 1;
            let (wm, bm) = if swap { (&bmode, &wmode) } else { (&wmode, &bmode) };
            let (wsearch, bsearch) = (wm == "search", bm == "search");
            Spec {
                no: g + 1,
                seed: seed0 + g * 0x9E3779B9,
                wsearch,
                bsearch,
                opening: if n_open > 0 { Some(((g / 2) % n_open) as usize) } else { None },
                white_name: tag(wsearch),
                black_name: tag(bsearch),
            }
        })
        .collect();
    let nn = net::Nano::load(&path).expect("load net");
    let (tx, rx) = mpsc::channel::<Done>();
    let t0 = std::time::Instant::now();
    std::thread::scope(|scope| {
        let chunk = (games.max(1) as usize / workers.max(1) + 1).max(1);
        for chunk_specs in specs.chunks(chunk) {
            let tx = tx.clone();
            let (nn, server) = (&nn, server.clone());
            scope.spawn(move || {
                for spec in chunk_specs {
                    let done = play_one(nn, &server, spec, temp, greedy_after, sims, 600);
                    tx.send(done).unwrap();
                }
            });
        }
        drop(tx);
    });
    let mut ordered = BTreeMap::new();
    for done in rx {
        ordered.insert(done.no, done);
    }
    let (mut sw, mut sl, mut dr) = (0u64, 0u64, 0u64);
    let (mut w, mut b, mut dd) = (0u64, 0u64, 0u64);
    let mut pgn = String::new();
    for (_, done) in &ordered {
        if done.wsearch != done.bsearch {
            let search_white = done.wsearch;
            match done.res.as_str() {
                "1-0" if search_white => sw += 1,
                "0-1" if !search_white => sw += 1,
                "1-0" | "0-1" => sl += 1,
                _ => dr += 1,
            }
            println!("game {}: {} S{} O{} D{}", done.no, done.res, sw, sl, dr);
        } else {
            match done.res.as_str() {
                "1-0" => w += 1,
                "0-1" => b += 1,
                _ => dd += 1,
            }
            println!("game {}: {} W{} B{} D{}", done.no, done.res, w, b, dd);
        }
        pgn.push_str(&done.pgn);
    }
    std::fs::write(&outp, &pgn).expect("write pgn");
    println!("wrote {outp} ({games} games, {:?})", t0.elapsed());
}
