//! A fixed-capacity list on the stack that touches only the slots in use.
//!
//! The search keeps two such lists per node (the failed quiet moves for the history update,
//! the scored captures in quiescence). A plain `[T; N]` has to be filled first, which writes
//! every slot at every node whether or not the node uses it. This list leaves the slots
//! uninitialised until `push` writes them and hands out only the live prefix.

use std::mem::MaybeUninit;

/// Up to `N` copies of a `Copy` value; only the first `len` slots are ever written or read.
pub struct FixedList<T: Copy, const N: usize> {
    /// Slots `..len` are initialised, the rest are not.
    slots: [MaybeUninit<T>; N],
    len: usize,
}

impl<T: Copy, const N: usize> FixedList<T, N> {
    /// An empty list. Writes nothing to the slots.
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            slots: [const { MaybeUninit::uninit() }; N],
            len: 0,
        }
    }

    /// Append `value`. Returns false, leaving the list as it was, when it is full.
    #[inline(always)]
    #[must_use]
    pub fn push(&mut self, value: T) -> bool {
        if self.len == N {
            return false;
        }
        self.slots[self.len].write(value);
        self.len += 1;
        true
    }

    /// Drop all entries (the slots stay as they are: nothing reads past `len`).
    #[inline(always)]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Number of live entries.
    #[inline(always)]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// The live entries.
    #[inline(always)]
    pub fn as_slice(&self) -> &[T] {
        // SAFETY: `push` initialises slot `len` before it grows `len`, so slots `..len` hold
        // values; `MaybeUninit<T>` has the same layout as `T`; `len <= N` by `push`.
        unsafe { std::slice::from_raw_parts(self.slots.as_ptr().cast::<T>(), self.len) }
    }

    /// The live entries, mutably.
    #[inline(always)]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        // SAFETY: as in `as_slice`.
        unsafe { std::slice::from_raw_parts_mut(self.slots.as_mut_ptr().cast::<T>(), self.len) }
    }
}

impl<T: Copy, const N: usize> Default for FixedList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn empty_list_has_an_empty_slice() {
        let list = FixedList::<u32, 4>::new();
        assert!(list.is_empty());
        assert_eq!(list.len(), 0);
        assert!(list.as_slice().is_empty());
    }

    #[test]
    fn one_entry() {
        let mut list = FixedList::<u32, 4>::new();
        assert!(list.push(7));
        assert_eq!(list.as_slice(), &[7]);
        assert_eq!(list.len(), 1);
    }

    #[test]
    fn a_full_list_refuses_more_and_keeps_its_entries() {
        let mut list = FixedList::<u32, 3>::new();
        assert!(list.push(1) && list.push(2) && list.push(3));
        assert!(!list.push(4));
        assert_eq!(list.as_slice(), &[1, 2, 3]);
    }

    #[test]
    fn capacity_of_one_and_zero() {
        let mut one = FixedList::<u8, 1>::new();
        assert!(one.push(9));
        assert!(!one.push(10));
        assert_eq!(one.as_slice(), &[9]);
        let mut zero = FixedList::<u8, 0>::new();
        assert!(!zero.push(1));
        assert!(zero.as_slice().is_empty());
    }

    #[test]
    fn clear_forgets_the_entries_and_the_slots_are_reused() {
        let mut list = FixedList::<u32, 2>::new();
        assert!(list.push(1) && list.push(2));
        list.clear();
        assert!(list.is_empty());
        assert!(list.push(5));
        assert_eq!(list.as_slice(), &[5]);
    }

    #[test]
    fn mutating_the_slice_changes_the_entries() {
        let mut list = FixedList::<u32, 4>::new();
        assert!(list.push(1) && list.push(2) && list.push(3));
        list.as_mut_slice().reverse();
        assert_eq!(list.as_slice(), &[3, 2, 1]);
    }
}
