//! Sets of code addresses.
//!
//! Code is dense: where one address is in a set, many near it are too. These
//! sets find the page of an address by hashing and the address in it by its
//! offset, which takes a fraction of the time and memory of hashing or
//! sorting every address.

use crate::hash::IntMap;

const PAGE: usize = 4096;

fn split(addr: u64) -> (u64, usize) {
    (addr / PAGE as u64, addr as usize % PAGE)
}

/// A `T` for each page something was added to.
#[derive(Debug)]
struct Pages<T> {
    index: IntMap<u64, u32>,
    /// With their page numbers.
    pages: Vec<(u64, T)>,
}

impl<T> Default for Pages<T> {
    fn default() -> Self {
        Pages {
            index: IntMap::default(),
            pages: vec![],
        }
    }
}

impl<T> Pages<T> {
    #[inline]
    fn get(&self, page: u64) -> Option<&T> {
        self.index.get(&page).map(|&i| &self.pages[i as usize].1)
    }

    #[inline]
    fn get_or_add(&mut self, page: u64, new: impl FnOnce() -> T) -> &mut T {
        let i = *self.index.entry(page).or_insert_with(|| {
            self.pages.push((page, new()));
            self.pages.len() as u32 - 1
        });
        &mut self.pages[i as usize].1
    }
}

const WORDS: usize = PAGE / 64;

/// A set of addresses.
#[derive(Debug, Default)]
pub struct AddrSet {
    /// One bit per address. No page is empty.
    pages: Pages<[u64; WORDS]>,
    len: usize,
}

impl AddrSet {
    /// Returns whether `addr` is new.
    #[inline]
    pub fn insert(&mut self, addr: u64) -> bool {
        let (page, at) = split(addr);
        let word = &mut self.pages.get_or_add(page, || [0; WORDS])[at / 64];
        let bit = 1 << (at % 64);
        let new = *word & bit == 0;
        *word |= bit;
        self.len += new as usize;
        new
    }

    #[inline]
    pub fn contains(&self, addr: &u64) -> bool {
        let (page, at) = split(*addr);
        self.pages
            .get(page)
            .is_some_and(|words| words[at / 64] >> (at % 64) & 1 != 0)
    }

    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The addresses in ascending order.
    pub fn iter(&self) -> impl Iterator<Item = u64> + '_ {
        let mut pages: Vec<&(u64, [u64; WORDS])> = self.pages.pages.iter().collect();
        pages.sort_unstable_by_key(|p| p.0);
        pages.into_iter().flat_map(|(page, words)| {
            let page = page * PAGE as u64;
            words.iter().enumerate().flat_map(move |(i, &word)| {
                let mut left = word;
                std::iter::from_fn(move || {
                    let bit = (left != 0).then(|| left.trailing_zeros() as u64)?;
                    left &= left - 1;
                    Some(page + i as u64 * 64 + bit)
                })
            })
        })
    }

    /// The last address up to `addr`, itself included.
    pub fn last_up_to(&self, addr: u64) -> Option<u64> {
        let (page, at) = split(addr);
        let last = |page: u64, words: &[u64; WORDS], end: usize| {
            let at = (0..=end)
                .rev()
                .find(|at| words[at / 64] >> (at % 64) & 1 != 0)?;
            Some(page * PAGE as u64 + at as u64)
        };
        let here = self.pages.get(page).and_then(|w| last(page, w, at));
        here.or_else(|| {
            let before = self.pages.pages.iter().filter(|p| p.0 < page);
            let (page, words) = before.max_by_key(|p| p.0)?;
            last(*page, words, PAGE - 1)
        })
    }

    /// The first address from `addr` on, itself included.
    pub fn first_from(&self, addr: u64) -> Option<u64> {
        let (page, at) = split(addr);
        let first = |page: u64, words: &[u64; WORDS], start: usize| {
            let at = (start..PAGE).find(|at| words[at / 64] >> (at % 64) & 1 != 0)?;
            Some(page * PAGE as u64 + at as u64)
        };
        let here = self.pages.get(page).and_then(|w| first(page, w, at));
        here.or_else(|| {
            let after = self.pages.pages.iter().filter(|p| p.0 > page);
            let (page, words) = after.min_by_key(|p| p.0)?;
            first(*page, words, 0)
        })
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    /// Addresses in a few pages, at the ends of the address space too.
    fn some_addresses() -> Vec<u64> {
        let mut x = 1u64;
        let spread = (0..3000).map(|_| {
            x = x.wrapping_mul(0x5851_f42d_4c95_7f2d).wrapping_add(1);
            0x40_0000 + (x >> 40) % 0x9000 + (x >> 60) * 0x10_0000
        });
        let ends = [0, 1, 63, 64, 4095, 4096, u64::MAX - 1, u64::MAX];
        spread.chain(ends).collect()
    }

    #[test]
    fn a_set_is_like_a_sorted_one() {
        let (mut set, mut sorted) = (AddrSet::default(), BTreeSet::new());
        assert!(set.is_empty());
        assert_eq!((set.last_up_to(5), set.first_from(5)), (None, None));
        for a in some_addresses() {
            assert_eq!(set.insert(a), sorted.insert(a));
            assert_eq!(set.len(), sorted.len());
        }
        assert!(set.iter().eq(sorted.iter().copied()));
        for a in some_addresses() {
            for a in [a, a.wrapping_add(1), a.wrapping_sub(1), a ^ 0x5000] {
                assert_eq!(set.contains(&a), sorted.contains(&a));
                assert_eq!(set.last_up_to(a), sorted.range(..=a).next_back().copied());
                assert_eq!(set.first_from(a), sorted.range(a..).next().copied());
            }
        }
    }
}
