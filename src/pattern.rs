use color_eyre::eyre::{Result, ensure, eyre};
use std::collections::BTreeMap;

const ALPHABET: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
pub const MAX_LEN: usize = 10;

/// Prefix patterns over the first 64 bits of a public key, grouped by mask.
#[derive(Clone, Debug)]
pub struct Matcher {
    pub groups: Vec<(u64, Vec<u64>)>,
}

impl Matcher {
    pub fn new(prefixes: &[String], ignore_case: bool) -> Result<Matcher> {
        let mut by_mask = BTreeMap::<u64, Vec<u64>>::new();
        for p in prefixes {
            ensure!(
                (1..=MAX_LEN).contains(&p.len()),
                "prefix {p:?} must be 1..={MAX_LEN} characters"
            );
            let mut variants = vec![0u64];
            for (i, c) in p.bytes().enumerate() {
                let value = ALPHABET.iter().position(|&a| a == c).ok_or_else(|| {
                    eyre!("prefix {p:?} has non-base64 character {:?}", c as char)
                })?;
                let shift = 58 - 6 * i;
                let len = variants.len();
                if ignore_case && c.is_ascii_alphabetic() {
                    // Uppercase and lowercase letters occupy adjacent blocks of 26.
                    let other = if c.is_ascii_uppercase() {
                        value + 26
                    } else {
                        value - 26
                    };
                    for j in 0..len {
                        variants.push(variants[j] | (other as u64) << shift);
                    }
                }
                for v in &mut variants[..len] {
                    *v |= (value as u64) << shift;
                }
            }
            by_mask
                .entry(u64::MAX << (64 - 6 * p.len()))
                .or_default()
                .extend(variants);
        }
        // Ascending masks visit shorter prefixes first. Keep the groups disjoint
        // so summing their probabilities gives the probability of the union.
        let mut groups: Vec<(u64, Vec<u64>)> = Vec::new();
        for (mask, mut values) in by_mask {
            values.sort_unstable();
            values.dedup();
            values.retain(|v| {
                !groups
                    .iter()
                    .any(|(m, vs)| vs.binary_search(&(v & m)).is_ok())
            });
            if !values.is_empty() {
                groups.push((mask, values));
            }
        }
        Ok(Matcher { groups })
    }

    #[inline(always)]
    pub fn matches(&self, x: u64) -> bool {
        self.groups
            .iter()
            .any(|(m, v)| v.binary_search(&(x & m)).is_ok())
    }

    /// Bit `c` of entry `i` is set if some pattern allows base64 character `c` at position `i`.
    pub fn char_sets(&self) -> [u64; 6] {
        std::array::from_fn(|i| {
            let shift = 58 - 6 * i;
            let chars = |(m, v): &(u64, Vec<u64>)| match m >> shift & 0x3f {
                0 => !0,
                _ => v.iter().fold(0, |bits, v| bits | 1 << (v >> shift & 0x3f)),
            };
            self.groups.iter().map(chars).fold(0, |a, b| a | b)
        })
    }

    /// Length of the shortest pattern.
    pub fn min_len(&self) -> u32 {
        self.groups
            .iter()
            .map(|g| g.0.count_ones() / 6)
            .min()
            .unwrap_or(0)
    }

    /// Probability that a random key matches.
    pub fn probability(&self) -> f64 {
        self.groups
            .iter()
            .map(|(m, v)| v.len() as f64 / 2f64.powi(m.count_ones() as i32))
            .sum()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use base64::{Engine, engine::general_purpose::STANDARD};

    fn key_prefix(bytes: &[u8; 32]) -> u64 {
        u64::from_be_bytes(bytes[..8].try_into().unwrap())
    }

    #[test]
    fn matches_base64() {
        let mut key = [0u8; 32];
        getrandom::fill(&mut key).unwrap();
        let b64 = STANDARD.encode(key);
        for n in 1..=MAX_LEN {
            let m = Matcher::new(&[b64[..n].to_string()], false).unwrap();
            assert!(m.matches(key_prefix(&key)));
        }
        let m = Matcher::new(&[b64[..6].to_lowercase()], true).unwrap();
        assert!(m.matches(key_prefix(&key)));
    }

    #[test]
    fn case_expansion() {
        let m = Matcher::new(&["ab1".into(), "AB1".into()], true).unwrap();
        assert_eq!(m.groups.len(), 1);
        assert_eq!(m.groups[0].1.len(), 4);
        assert_eq!(
            m.char_sets()[..3],
            [1 << 0 | 1 << 26, 1 << 1 | 1 << 27, 1 << 53]
        );
        assert_eq!(m.min_len(), 3);
        let m = Matcher::new(&["b".into(), "Ab".into()], false).unwrap();
        assert_eq!(m.char_sets()[..2], [1 << 0 | 1 << 27, !0]);
        assert_eq!(m.min_len(), 1);
        assert!(Matcher::new(&["a-b".into()], false).is_err());
        assert!(Matcher::new(&["abcdefghijk".into()], false).is_err());
    }

    #[test]
    fn overlapping_prefixes_count_once() {
        let prefixes = ["Abc", "B", "a", "Ab"].map(str::to_owned);
        let m = Matcher::new(&prefixes, true).unwrap();
        assert_eq!(m.groups.len(), 1);
        assert_eq!(m.probability(), 4.0 / 64.0);
    }
}
