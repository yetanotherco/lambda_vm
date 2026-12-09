use crate::table::Table;
use math::field::traits::{IsField, IsSubFieldOf};
use math::field::{element::FieldElement, traits::IsFFTField};
#[cfg(feature = "parallel")]
use rayon::prelude::{IndexedParallelIterator, ParallelIterator, ParallelSliceMut};

/// A two-dimensional representation of an execution trace of the STARK
/// protocol.
///
/// For the moment it is mostly a wrapper around the `Table` struct. It is a
/// layer above the raw two-dimensional table, with functionality relevant to the
/// STARK protocol, such as the step size (number of consecutive rows of the table)
/// of the computation being proven.
#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub struct TraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsField,
{
    pub main_table: Table<F>,
    pub aux_table: Table<E>,
    pub num_main_columns: usize,
    pub num_aux_columns: usize,
    pub step_size: usize,
    /// The main trace packed at the bytes its columns need
    /// ([`Self::pack_main_narrow`]), column by column: `main_table` then holds
    /// no data, only its width and height. Only the WHIR block prover packs a
    /// trace, and it takes the packed columns as they are.
    pub(crate) narrow_main: Option<multilinear::narrow::NarrowColumns>,
    /// The main trace held as the records its rows come from
    /// ([`Self::from_records_main`]): `main_table` then holds no data, only
    /// its width and height. Only the WHIR block prover takes such a trace;
    /// the card fills its columns from the records.
    pub(crate) records_main: Option<multilinear::records::Records>,
}

impl<F, E> TraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsFFTField,
{
    /// Creates a new TraceTable from from a one-dimensional array in row major order and the intended width of the table.
    /// Step size is how many are needed to represent a state of the VM
    pub fn new_main(
        main_data: Vec<FieldElement<F>>,
        num_main_columns: usize,
        step_size: usize,
    ) -> Self {
        let num_aux_columns = 0;
        let main_table = Table::new(main_data, num_main_columns);
        let aux_table = Table::new(Vec::new(), num_aux_columns);

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
            narrow_main: None,
            records_main: None,
        }
    }

    /// Creates a new TraceTable from its colummns
    /// Step size is how many are needed to represent a state of the VM
    pub fn from_columns(
        main_columns: Vec<Vec<FieldElement<F>>>,
        aux_columns: Vec<Vec<FieldElement<E>>>,
        step_size: usize,
    ) -> Self {
        let num_main_columns = main_columns.len();
        let num_aux_columns = aux_columns.len();

        let main_table = Table::from_columns(main_columns);
        let aux_table = Table::from_columns(aux_columns);

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
            narrow_main: None,
            records_main: None,
        }
    }

    pub fn from_columns_main(columns: Vec<Vec<FieldElement<F>>>, step_size: usize) -> Self {
        let num_main_columns = columns.len();
        let num_aux_columns = 0;
        let main_table = Table::from_columns(columns);
        let aux_table = Table::from_columns(Vec::new());

        Self {
            main_table,
            aux_table,
            num_main_columns,
            num_aux_columns,
            step_size,
            narrow_main: None,
            records_main: None,
        }
    }

    pub fn num_rows(&self) -> usize {
        self.main_table.height
    }

    /// Packs the main trace at the bytes its columns need
    /// ([`multilinear::narrow::NarrowColumns::pack_row_major`]) and frees the
    /// 64-bit copy; the raw words come back bit for bit. Only a Goldilocks
    /// trace held whole in memory packs: `false` leaves the trace as it was.
    pub fn pack_main_narrow(&mut self) -> bool
    where
        F: 'static,
    {
        if self.narrow_main.is_some() {
            return true;
        }
        let table = &self.main_table;
        if std::any::TypeId::of::<F>()
            != std::any::TypeId::of::<math::field::goldilocks::GoldilocksField>()
            || table.width == 0
            || table.data.len() != table.width * table.height
        {
            return false;
        }
        // SAFETY: `F == GoldilocksField`, a transparent wrapper over `u64`.
        let words = unsafe {
            core::slice::from_raw_parts(table.data.as_ptr() as *const u64, table.data.len())
        };
        let Some(packed) = multilinear::narrow::NarrowColumns::pack_row_major(words, table.width)
        else {
            return false;
        };
        self.main_table.data = Vec::new();
        self.narrow_main = Some(packed);
        true
    }

    /// A trace held packed from the start: `packed`'s rows and columns, with
    /// no 64-bit copy ever made (the prover's G-pack). `Err` gives `packed`
    /// back where a trace cannot be held packed, as [`Self::pack_main_narrow`]
    /// refuses it: not Goldilocks, or no columns.
    pub fn try_from_narrow_main(
        packed: multilinear::narrow::NarrowColumns,
        step_size: usize,
    ) -> Result<Self, multilinear::narrow::NarrowColumns>
    where
        F: 'static,
    {
        if std::any::TypeId::of::<F>()
            != std::any::TypeId::of::<math::field::goldilocks::GoldilocksField>()
            || packed.cols() == 0
        {
            return Err(packed);
        }
        let mut trace = Self::new_main(Vec::new(), packed.cols(), step_size);
        trace.main_table.height = packed.rows();
        trace.narrow_main = Some(packed);
        Ok(trace)
    }

    /// A trace held as the records its rows come from: `records`' rows and
    /// columns, with no column of words made on the host. `Err` gives
    /// `records` back where a trace cannot be held so: not Goldilocks, or no
    /// columns.
    pub fn try_from_records_main(
        records: multilinear::records::Records,
        step_size: usize,
    ) -> Result<Self, multilinear::records::Records>
    where
        F: 'static,
    {
        if std::any::TypeId::of::<F>()
            != std::any::TypeId::of::<math::field::goldilocks::GoldilocksField>()
            || records.cols() == 0
        {
            return Err(records);
        }
        let mut trace = Self::new_main(Vec::new(), records.cols(), step_size);
        trace.main_table.height = records.rows();
        trace.records_main = Some(records);
        Ok(trace)
    }

    /// The records the main trace is held as, when it is.
    pub fn records_main(&self) -> Option<&multilinear::records::Records> {
        self.records_main.as_ref()
    }

    /// Takes the records out, leaving the table's shape.
    pub fn take_records_main(&mut self) -> Option<multilinear::records::Records> {
        self.records_main.take()
    }

    /// The packed main trace, when [`Self::pack_main_narrow`] packed it.
    pub fn narrow_main(&self) -> Option<&multilinear::narrow::NarrowColumns> {
        self.narrow_main.as_ref()
    }

    /// The packed main trace, to edit in place (a cell rewritten within its
    /// column's width).
    pub fn narrow_main_mut(&mut self) -> Option<&mut multilinear::narrow::NarrowColumns> {
        self.narrow_main.as_mut()
    }

    /// Takes the packed main trace out, leaving the table's shape.
    pub fn take_narrow_main(&mut self) -> Option<multilinear::narrow::NarrowColumns> {
        self.narrow_main.take()
    }

    /// Free the auxiliary columns, keeping the declared aux width.
    ///
    /// Called by `multi_prove` under `ResidencyMode::RecomputeLde` once a
    /// table's proof exists: `allocate_aux_table` writes the LogUp columns into
    /// this caller-owned trace and nothing reads them afterwards, so under that
    /// mode they are released rather than carried to the end of the prove.
    /// Callers that do read a trace's aux columns after proving must use
    /// `ResidencyMode::Retain`.
    pub fn release_aux_columns(&mut self) {
        self.aux_table = Table::new(Vec::new(), self.aux_table.width);
    }

    pub fn num_steps(&self) -> usize {
        debug_assert!(self.main_table.height.is_multiple_of(self.step_size));
        self.main_table.height / self.step_size
    }

    /// Given a particular step of the computation represented on the trace,
    /// returns the row of the underlying table.
    pub fn step_to_row(&self, step: usize) -> usize {
        self.step_size * step
    }

    pub fn num_cols(&self) -> usize {
        self.main_table.width + self.aux_table.width
    }

    pub fn columns_main(&self) -> Vec<Vec<FieldElement<F>>> {
        self.main_table.columns()
    }

    pub fn columns_aux(&self) -> Vec<Vec<FieldElement<E>>> {
        self.aux_table.columns()
    }

    /// Given a row and a column index, gives stored value in that position
    pub fn get_main(&self, row: usize, col: usize) -> &FieldElement<F> {
        self.main_table.get(row, col)
    }

    /// Given a row and a column index, gives stored value in that position
    pub fn get_aux(&self, row: usize, col: usize) -> &FieldElement<E> {
        self.aux_table.get(row, col)
    }

    pub fn set_main(&mut self, row: usize, col: usize, value: FieldElement<F>) {
        self.main_table.set(row, col, value);
    }

    pub fn set_aux(&mut self, row: usize, col: usize, value: FieldElement<E>) {
        self.aux_table.set(row, col, value);
    }

    /// Allocates the auxiliary table with zeros.
    /// Single allocation - efficient for large tables.
    pub fn allocate_aux_table(&mut self, num_aux_columns: usize) {
        let num_rows = self.num_rows();
        let aux_data = vec![FieldElement::<E>::zero(); num_rows * num_aux_columns];
        self.aux_table = Table::new(aux_data, num_aux_columns);
        self.num_aux_columns = num_aux_columns;
    }

    /// Extract main columns as owned vectors, each allocated at `capacity`.
    /// Pass the LDE size so downstream FFT expansion is in-place.
    pub fn extract_columns_main(&self, capacity: usize) -> Vec<Vec<FieldElement<F>>> {
        self.main_table.extract_columns(capacity)
    }

    /// Extract auxiliary columns as owned vectors, each allocated at `capacity`.
    pub fn extract_columns_aux(&self, capacity: usize) -> Vec<Vec<FieldElement<E>>> {
        self.aux_table.extract_columns(capacity)
    }

    /// Borrow the row-major main-trace buffer + its width. The trace `Table` is
    /// already stored row-major, so this is zero-copy — it feeds the batched
    /// row-major LDE without the col→row transpose `extract_columns_main` pays.
    pub fn main_data_row_major(&self) -> (&[FieldElement<F>], usize) {
        (self.main_table.row_major_data(), self.main_table.width)
    }

    /// Row-major aux-trace buffer + its width (empty / width 0 when no aux).
    pub fn aux_data_row_major(&self) -> (&[FieldElement<E>], usize) {
        (self.aux_table.row_major_data(), self.aux_table.width)
    }
}
/// Row-major LDE trace table.
///
/// Stores LDE evaluations in flat row-major buffers (`num_rows * num_cols`), so
/// each row is a contiguous slice. This is the layout the batched row-major FFT
/// (`coset_lde_full_expand_row_major`) produces directly and that the Merkle
/// commit consumes without gathering across columns — the win behind the
/// row-major LDE rework (batched twiddle reuse in the FFT + contiguous leaves).
pub struct LDETraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E> + IsField,
{
    /// Row-major main-trace buffer of length `num_rows * num_main_cols`.
    pub(crate) main_data: Vec<FieldElement<F>>,
    /// Row-major auxiliary-trace buffer of length `num_rows * num_aux_cols`.
    pub(crate) aux_data: Vec<FieldElement<E>>,
    pub(crate) num_main_cols: usize,
    pub(crate) num_aux_cols: usize,
    pub(crate) num_rows: usize,
    pub(crate) lde_step_size: usize,
    pub(crate) blowup_factor: usize,
}

impl<F, E> LDETraceTable<F, E>
where
    E: IsField,
    F: IsSubFieldOf<E>,
{
    /// Build a row-major LDETraceTable by consuming column vectors and
    /// transposing them once into the flat buffers. The transpose is the only
    /// O(N · M) data shuffle the table sees — every subsequent row access is a
    /// contiguous slice. Used by the preprocessed / column-input path; the
    /// batched-LDE fast path uses [`Self::from_row_major`] (no transpose).
    pub fn from_columns(
        main_columns: Vec<Vec<FieldElement<F>>>,
        aux_columns: Vec<Vec<FieldElement<E>>>,
        trace_step_size: usize,
        blowup_factor: usize,
    ) -> Self
    where
        FieldElement<F>: Send + Sync,
        FieldElement<E>: Send + Sync,
        Vec<FieldElement<F>>: Sync,
        Vec<FieldElement<E>>: Sync,
    {
        let lde_step_size = trace_step_size * blowup_factor;
        let num_main_cols = main_columns.len();
        let num_aux_cols = aux_columns.len();
        let num_rows = if num_main_cols > 0 {
            main_columns[0].len()
        } else if num_aux_cols > 0 {
            aux_columns[0].len()
        } else {
            0
        };

        // Parallel col-major → row-major transpose: each row chunk gathers from
        // the source columns independently.
        let mut main_data: Vec<FieldElement<F>> =
            vec![FieldElement::<F>::zero(); num_rows * num_main_cols];
        if num_main_cols > 0 {
            #[cfg(feature = "parallel")]
            {
                main_data
                    .par_chunks_exact_mut(num_main_cols)
                    .enumerate()
                    .for_each(|(row, dst)| {
                        for (col, src_col) in main_columns.iter().enumerate() {
                            dst[col] = src_col[row].clone();
                        }
                    });
            }
            #[cfg(not(feature = "parallel"))]
            {
                for (row, dst) in main_data.chunks_exact_mut(num_main_cols).enumerate() {
                    for (col, src_col) in main_columns.iter().enumerate() {
                        dst[col] = src_col[row].clone();
                    }
                }
            }
        }

        let mut aux_data: Vec<FieldElement<E>> =
            vec![FieldElement::<E>::zero(); num_rows * num_aux_cols];
        if num_aux_cols > 0 {
            #[cfg(feature = "parallel")]
            {
                aux_data
                    .par_chunks_exact_mut(num_aux_cols)
                    .enumerate()
                    .for_each(|(row, dst)| {
                        for (col, src_col) in aux_columns.iter().enumerate() {
                            dst[col] = src_col[row].clone();
                        }
                    });
            }
            #[cfg(not(feature = "parallel"))]
            {
                for (row, dst) in aux_data.chunks_exact_mut(num_aux_cols).enumerate() {
                    for (col, src_col) in aux_columns.iter().enumerate() {
                        dst[col] = src_col[row].clone();
                    }
                }
            }
        }

        Self {
            main_data,
            aux_data,
            num_main_cols,
            num_aux_cols,
            num_rows,
            lde_step_size,
            blowup_factor,
        }
    }

    /// Build an LDETraceTable directly from row-major flat buffers. Skips the
    /// O(N·M) col→row transpose that `from_columns` pays — the caller produces
    /// the buffers row-major already (e.g. via `coset_lde_full_expand_row_major`).
    pub fn from_row_major(
        main_data: Vec<FieldElement<F>>,
        num_main_cols: usize,
        aux_data: Vec<FieldElement<E>>,
        num_aux_cols: usize,
        trace_step_size: usize,
        blowup_factor: usize,
    ) -> Self {
        let lde_step_size = trace_step_size * blowup_factor;
        let num_rows = if num_main_cols > 0 {
            debug_assert_eq!(main_data.len() % num_main_cols, 0);
            main_data.len() / num_main_cols
        } else if num_aux_cols > 0 {
            debug_assert_eq!(aux_data.len() % num_aux_cols, 0);
            aux_data.len() / num_aux_cols
        } else {
            0
        };

        Self {
            main_data,
            aux_data,
            num_main_cols,
            num_aux_cols,
            num_rows,
            lde_step_size,
            blowup_factor,
        }
    }

    pub fn num_main_cols(&self) -> usize {
        self.num_main_cols
    }

    pub fn num_aux_cols(&self) -> usize {
        self.num_aux_cols
    }

    pub fn num_rows(&self) -> usize {
        self.num_rows
    }

    /// Get a single main-trace element by (row, col).
    #[inline]
    pub fn get_main(&self, row: usize, col: usize) -> &FieldElement<F> {
        &self.main_data[row * self.num_main_cols + col]
    }

    /// Get a single aux-trace element by (row, col).
    #[inline]
    pub fn get_aux(&self, row: usize, col: usize) -> &FieldElement<E> {
        &self.aux_data[row * self.num_aux_cols + col]
    }

    /// Borrow a full main-trace row as a contiguous slice (row-major buffer).
    #[inline]
    pub fn main_row(&self, row: usize) -> &[FieldElement<F>] {
        &self.main_data[row * self.num_main_cols..(row + 1) * self.num_main_cols]
    }

    /// Borrow a full aux-trace row as a contiguous slice (row-major buffer).
    #[inline]
    pub fn aux_row(&self, row: usize) -> &[FieldElement<E>] {
        &self.aux_data[row * self.num_aux_cols..(row + 1) * self.num_aux_cols]
    }

    /// Gather a full main-trace row into an owned Vec.
    /// Used by `open_trace_polys` (called ~30 times per table, allocation is negligible).
    pub fn gather_main_row(&self, row_idx: usize) -> Vec<FieldElement<F>> {
        (0..self.num_main_cols())
            .map(|col| self.get_main(row_idx, col).clone())
            .collect()
    }

    /// Gather a range of main-trace columns for a given row.
    /// Used by `open_trace_polys_with_columns` for preprocessed table openings.
    pub fn gather_main_row_range(
        &self,
        row_idx: usize,
        col_start: usize,
        col_end: usize,
    ) -> Vec<FieldElement<F>> {
        (col_start..col_end)
            .map(|col| self.get_main(row_idx, col).clone())
            .collect()
    }

    /// Gather a full aux-trace row into an owned Vec.
    pub fn gather_aux_row(&self, row_idx: usize) -> Vec<FieldElement<E>> {
        (0..self.num_aux_cols())
            .map(|col| self.get_aux(row_idx, col).clone())
            .collect()
    }

    pub fn num_steps(&self) -> usize {
        let height = self.num_rows();
        debug_assert!(height.is_multiple_of(self.lde_step_size));
        height / self.lde_step_size
    }

    pub fn step_to_row(&self, step: usize) -> usize {
        self.lde_step_size * step
    }
}
