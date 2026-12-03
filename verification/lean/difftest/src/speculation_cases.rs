use crate::score::{DiscScore, Score};
use std::io::{self, Write};

include!(concat!(env!("OUT_DIR"), "/speculation_guess_source.rs"));

pub fn write_cases(out: &mut impl Write) -> io::Result<()> {
    let inf = Score::INF.value();
    let bounds = [
        -inf, -16640, -3162, -2650, -1025, -1024, -1023, -513, -512, -511, -257, -256, -255, -1, 0,
        1, 255, 256, 257, 511, 512, 513, 767, 768, 1023, 1024, 1025, 3143, 3655, 16384, 16640, inf,
    ];
    for alpha in bounds {
        for beta in bounds {
            let guess = unique_even_disc_score(Score::from_raw(alpha), Score::from_raw(beta));
            let guess = guess.map_or_else(|| "-".to_owned(), |score| score.value().to_string());
            writeln!(out, "{alpha} {beta} {guess}")?;
        }
    }
    Ok(())
}
