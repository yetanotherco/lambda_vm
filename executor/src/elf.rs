const EI_NIDENT: usize = 16;
// Section header types
const SHT_SYMTAB: u32 = 2;
// Section is loaded into memory at runtime (excludes .debug_* et al.)
const SHF_ALLOC: u64 = 0x2;
// Symbol types (lower 4 bits of st_info)
const STT_FUNC: u8 = 2;
// Section header size for 64-bit ELF
const SECTION_HEADER_SIZE: usize = 64;
// Symbol entry size for 64-bit ELF
const SYMBOL_ENTRY_SIZE: usize = 24;
const EM_RISCV: u16 = 243;
const ET_EXEC: u16 = 2;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 0x1;
const MAX_PROGRAM_HEADERS: usize = 256;
/// The most memory a program's PT_LOAD segments ask for, summed over them
/// (`p_memsz`): 256 MiB, about 100 times the largest guest's (ethrex asks for
/// 2.4 MiB), where a few crafted header bytes could otherwise make the loader
/// build a word for each of terabytes.
pub const MAX_LOADED_BYTES: u64 = 1 << 28;
const EXECUTABLE_HEADER_SIZE: usize = 64; // 64-bit ELF header is 64 bytes
const PROGRAM_HEADER_SIZE: usize = 56; // 64-bit program header is 56 bytes
const ELF_64_BIT: u8 = 2;
const ELF_LITTLE_ENDIAN: u8 = 1;
const ELF_CURRENT_VERSION: u8 = 1;

#[derive(Debug)]
pub struct ExecutableHeader {
    /// Magic number and other info
    _e_ident: [u8; EI_NIDENT],
    /// Object file type
    e_type: u16,
    /// Architecture
    e_machine: u16,
    /// Object file version
    _e_version: u32,
    /// Entry point virtual address (64-bit)
    e_entry: u64,
    /// Program header table file offset (64-bit)
    e_phoff: u64,
    /// Section header table file offset (64-bit)
    e_shoff: u64,
    /// Processor-specific flags
    _e_flags: u32,
    /// ELF header size in bytes
    _e_ehsize: u16,
    /// Program header table entry size
    e_phentsize: u16,
    /// Program header table entry count
    e_phnum: u16,
    /// Section header table entry size
    e_shentsize: u16,
    /// Section header table entry count
    e_shnum: u16,
    /// Section header string table index
    _e_shstrndx: u16,
}

#[derive(Debug)]
pub struct ProgramHeader {
    /// Segment type
    p_type: u32,
    /// Segment flags (moved in 64-bit format)
    p_flags: u32,
    /// Segment file offset (64-bit)
    p_offset: u64,
    /// Segment virtual address (64-bit)
    p_vaddr: u64,
    /// Segment physical address (64-bit)
    _p_paddr: u64,
    /// Segment size in file (64-bit)
    p_filesz: u64,
    /// Segment size in memory (64-bit)
    p_memsz: u64,
    /// Segment alignment (64-bit)
    _p_align: u64,
}

#[derive(Debug)]
pub struct ElfProgram {
    pub ehdr: ExecutableHeader,
    pub phdrs: Vec<ProgramHeader>,
}

impl ElfProgram {
    pub fn parse(input: &[u8]) -> Result<Self, ElfError> {
        let ehdr = ExecutableHeader::parse(input)?;
        let phdrs = Self::parse_phdrs(input, &ehdr)?;
        Ok(Self { ehdr, phdrs })
    }

    fn parse_phdrs(input: &[u8], ehdr: &ExecutableHeader) -> Result<Vec<ProgramHeader>, ElfError> {
        let phoff = usize::try_from(ehdr.e_phoff).map_err(|_| ElfError::InvalidOffset)?;
        let phentsize = ehdr.e_phentsize as usize;
        let phnum = ehdr.e_phnum as usize;
        if phnum > MAX_PROGRAM_HEADERS {
            return Err(ElfError::TooManyProgramHeaders);
        }
        let mut phdrs = Vec::with_capacity(phnum);
        for i in 0..phnum {
            let offset = phoff
                .checked_add(i.checked_mul(phentsize).ok_or(ElfError::InvalidProgram)?)
                .ok_or(ElfError::InvalidProgram)?;
            let end = offset
                .checked_add(phentsize)
                .ok_or(ElfError::InvalidProgram)?;
            // A header table past the end of the file is refused, not read.
            let header = input.get(offset..end).ok_or(ElfError::InvalidOffset)?;
            phdrs.push(ProgramHeader::parse(header)?);
        }
        Ok(phdrs)
    }
}

impl ExecutableHeader {
    pub fn parse(input: &[u8]) -> Result<Self, ElfError> {
        if input.len() < EXECUTABLE_HEADER_SIZE {
            return Err(ElfError::ExecutableHeaderSize);
        }
        let e_ident: [u8; EI_NIDENT] = input[0..EI_NIDENT]
            .try_into()
            .map_err(|_| ElfError::Casting)?;
        if e_ident[0] != 0x7F || e_ident[1] != b'E' || e_ident[2] != b'L' || e_ident[3] != b'F' {
            return Err(ElfError::InvalidELFMagicNumber);
        }
        if e_ident[4] != ELF_64_BIT {
            return Err(ElfError::Not64Bit);
        }
        if e_ident[5] != ELF_LITTLE_ENDIAN {
            return Err(ElfError::NotLittleEndian);
        }
        if e_ident[6] != ELF_CURRENT_VERSION {
            return Err(ElfError::InvalidElfVersion);
        }
        // 64-bit ELF header layout:
        // 0-15: e_ident
        // 16-17: e_type
        // 18-19: e_machine
        // 20-23: e_version
        // 24-31: e_entry (8 bytes)
        // 32-39: e_phoff (8 bytes)
        // 40-47: e_shoff (8 bytes)
        // 48-51: e_flags
        // 52-53: e_ehsize
        // 54-55: e_phentsize
        // 56-57: e_phnum
        // 58-59: e_shentsize
        // 60-61: e_shnum
        // 62-63: e_shstrndx
        let e_type = u16::from_le_bytes(input[16..18].try_into().map_err(|_| ElfError::Casting)?);
        let e_machine =
            u16::from_le_bytes(input[18..20].try_into().map_err(|_| ElfError::Casting)?);
        let e_version =
            u32::from_le_bytes(input[20..24].try_into().map_err(|_| ElfError::Casting)?);
        let e_entry = u64::from_le_bytes(input[24..32].try_into().map_err(|_| ElfError::Casting)?);
        let e_phoff = u64::from_le_bytes(input[32..40].try_into().map_err(|_| ElfError::Casting)?);
        let e_shoff = u64::from_le_bytes(input[40..48].try_into().map_err(|_| ElfError::Casting)?);
        let e_flags = u32::from_le_bytes(input[48..52].try_into().map_err(|_| ElfError::Casting)?);
        let e_ehsize = u16::from_le_bytes(input[52..54].try_into().map_err(|_| ElfError::Casting)?);
        let e_phentsize =
            u16::from_le_bytes(input[54..56].try_into().map_err(|_| ElfError::Casting)?);
        let e_phnum = u16::from_le_bytes(input[56..58].try_into().map_err(|_| ElfError::Casting)?);
        let e_shentsize =
            u16::from_le_bytes(input[58..60].try_into().map_err(|_| ElfError::Casting)?);
        let e_shnum = u16::from_le_bytes(input[60..62].try_into().map_err(|_| ElfError::Casting)?);
        let e_shstrndx =
            u16::from_le_bytes(input[62..64].try_into().map_err(|_| ElfError::Casting)?);
        Ok(Self {
            _e_ident: e_ident,
            e_type,
            e_machine,
            _e_version: e_version,
            e_entry,
            e_phoff,
            e_shoff,
            _e_flags: e_flags,
            _e_ehsize: e_ehsize,
            e_phentsize,
            e_phnum,
            e_shentsize,
            e_shnum,
            _e_shstrndx: e_shstrndx,
        })
    }
}

impl ProgramHeader {
    pub fn parse(input: &[u8]) -> Result<Self, ElfError> {
        if input.len() < PROGRAM_HEADER_SIZE {
            return Err(ElfError::ProgramHeaderSize);
        }
        // 64-bit program header layout:
        // 0-3: p_type
        // 4-7: p_flags
        // 8-15: p_offset (8 bytes)
        // 16-23: p_vaddr (8 bytes)
        // 24-31: p_paddr (8 bytes)
        // 32-39: p_filesz (8 bytes)
        // 40-47: p_memsz (8 bytes)
        // 48-55: p_align (8 bytes)
        let p_type = u32::from_le_bytes(input[0..4].try_into().map_err(|_| ElfError::Casting)?);
        let p_flags = u32::from_le_bytes(input[4..8].try_into().map_err(|_| ElfError::Casting)?);
        let p_offset = u64::from_le_bytes(input[8..16].try_into().map_err(|_| ElfError::Casting)?);
        let p_vaddr = u64::from_le_bytes(input[16..24].try_into().map_err(|_| ElfError::Casting)?);
        let p_paddr = u64::from_le_bytes(input[24..32].try_into().map_err(|_| ElfError::Casting)?);
        let p_filesz = u64::from_le_bytes(input[32..40].try_into().map_err(|_| ElfError::Casting)?);
        let p_memsz = u64::from_le_bytes(input[40..48].try_into().map_err(|_| ElfError::Casting)?);
        let p_align = u64::from_le_bytes(input[48..56].try_into().map_err(|_| ElfError::Casting)?);
        Ok(Self {
            p_type,
            p_flags,
            p_offset,
            p_vaddr,
            _p_paddr: p_paddr,
            p_filesz,
            p_memsz,
            _p_align: p_align,
        })
    }
}

/// A contiguous segment of instructions loaded from a PT_LOAD segment
#[derive(Debug, Clone)]
pub struct Segment {
    /// Base virtual address for this segment
    pub base_addr: u64,
    /// The 32-bit instruction words in this segment
    pub values: Vec<u32>,
    /// Whether this segment is executable (has PF_X flag)
    pub is_executable: bool,
}

pub struct Elf {
    pub entry_point: u64,
    /// Segments loaded from PT_LOAD headers, sorted by base_addr
    pub data: Vec<Segment>,
}

pub(crate) const WORD_SIZE: u64 = 4;

#[derive(Debug, thiserror::Error)]
pub enum ElfError {
    #[error("Not a 64-bit ELF")]
    Not64Bit,
    #[error("Not a RISC-V ELF")]
    NotRiscV,
    #[error("ELF is not executable")]
    NotExecutable,
    #[error("Entrypoint is invalid")]
    InvalidEntryPoint,
    #[error("ELF has too many program headers")]
    TooManyProgramHeaders,
    #[error("Program Header virtual address is unaligned")]
    UnalignedVAddr,
    #[error("Program Header address is too large")]
    AddrTooLarge,
    #[error("Program Header overlaps the reserved private-input region")]
    SegmentInPrivateInputRegion,
    #[error("Program Header offset is invalid")]
    InvalidOffset,
    #[error("Executable Header size is invalid")]
    ExecutableHeaderSize,
    #[error("Invalid ELF magic number")]
    InvalidELFMagicNumber,
    #[error("ELF is not little endian")]
    NotLittleEndian,
    #[error("Invalid ELF version")]
    InvalidElfVersion,
    #[error("Failed to cast")]
    Casting,
    #[error("Program Header size is invalid")]
    ProgramHeaderSize,
    #[error("Invalid program")]
    InvalidProgram,
    #[error("PT_LOAD segments ask for more than {MAX_LOADED_BYTES} bytes of memory in all")]
    SegmentsTooLarge,
    #[error("An executable segment holds address 0, the halted state's pc")]
    ExecutableSegmentAtZero,
    #[error("Two PT_LOAD segments overlap")]
    OverlappingSegments,
}

impl Elf {
    pub fn load(input: &[u8]) -> Result<Elf, ElfError> {
        let elf_program = ElfProgram::parse(input)?;
        if elf_program.ehdr.e_machine != EM_RISCV {
            return Err(ElfError::NotRiscV);
        }
        if elf_program.ehdr.e_type != ET_EXEC {
            return Err(ElfError::NotExecutable);
        }
        let entry_point: u64 = elf_program.ehdr.e_entry;
        // Entry 0 is the halted state: such a program would end before its
        // first instruction, without the halt call.
        if !entry_point.is_multiple_of(WORD_SIZE) || entry_point == 0 {
            return Err(ElfError::InvalidEntryPoint);
        }
        let phdrs = elf_program.phdrs;
        let loads = || {
            phdrs
                .iter()
                .filter(|program_header| program_header.p_type == PT_LOAD)
        };
        // Every segment's file bytes in the file, and the memory the segments
        // ask for bounded before any is built: a few header bytes can ask for
        // gigabytes of zeros (p_memsz) or reread the same file bytes in up to
        // MAX_PROGRAM_HEADERS segments.
        let mut loaded: u64 = 0;
        for program_header in loads() {
            let file_end = program_header
                .p_offset
                .checked_add(program_header.p_filesz)
                .ok_or(ElfError::InvalidOffset)?;
            if file_end > input.len() as u64 {
                return Err(ElfError::InvalidOffset);
            }
            if program_header.p_filesz > program_header.p_memsz {
                return Err(ElfError::InvalidProgram);
            }
            loaded = loaded
                .checked_add(program_header.p_memsz)
                .filter(|&total| total <= MAX_LOADED_BYTES)
                .ok_or(ElfError::SegmentsTooLarge)?;
        }
        // Build segments from PT_LOAD headers
        let mut segments: Vec<Segment> = Vec::new();
        for program_header in loads() {
            if !program_header.p_vaddr.is_multiple_of(WORD_SIZE) {
                return Err(ElfError::UnalignedVAddr);
            }
            // Reject ELF segments that reach the reserved private-input region. The verifier
            // recomputes ELF-backed genesis, but the prover commits private pages to hide
            // their contents. Placing ELF bytes there would leave their genesis unbound.
            // Reserve the whole high region, including the extra page a length prefix can
            // require at the maximum input size.
            if program_header.p_memsz > 0 {
                use crate::vm::memory::PRIVATE_INPUT_START_INDEX;
                // `checked_add` (not saturating): an overflowing `p_vaddr + p_memsz` is a
                // malformed segment and is rejected explicitly as `AddrTooLarge`, rather than
                // saturating to `u64::MAX` and being reported under the wrong error.
                let seg_end = program_header
                    .p_vaddr
                    .checked_add(program_header.p_memsz)
                    .ok_or(ElfError::AddrTooLarge)?;
                if seg_end > PRIVATE_INPUT_START_INDEX {
                    return Err(ElfError::SegmentInPrivateInputRegion);
                }
            }
            let mut values = Vec::new();
            for i in (0..program_header.p_memsz).step_by(WORD_SIZE as usize) {
                let word = if i < program_header.p_filesz {
                    // Read initialized data from file
                    let remaining = program_header.p_filesz - i;
                    let len = remaining.min(WORD_SIZE);
                    let mut word = 0u32;
                    for j in 0..len {
                        // The untrusted file offset can overflow when incremented. Reject it
                        // explicitly before the bounds check so a wrapped offset cannot read other
                        // bytes.
                        let offset = program_header
                            .p_offset
                            .checked_add(i)
                            .and_then(|o| o.checked_add(j))
                            .ok_or(ElfError::InvalidOffset)?
                            as usize;
                        let byte = input.get(offset).ok_or(ElfError::InvalidOffset)?;
                        word |= (*byte as u32)
                            .checked_shl((j as u32).checked_mul(8).ok_or(ElfError::InvalidProgram)?)
                            .ok_or(ElfError::InvalidProgram)?;
                    }
                    word
                } else {
                    // BSS section - zero-initialized
                    0
                };
                values.push(word);
            }
            if !values.is_empty() {
                let is_executable = (program_header.p_flags & PF_X) != 0;
                // pc 0 is the executor's halted state and has no rule in the
                // AIR: no instruction may sit there, so a jump to 0 has no
                // DECODE row. A segment's span cannot wrap (checked above), so
                // it holds address 0 exactly when it starts there.
                if is_executable && program_header.p_vaddr == 0 {
                    return Err(ElfError::ExecutableSegmentAtZero);
                }
                segments.push(Segment {
                    base_addr: program_header.p_vaddr,
                    values,
                    is_executable,
                });
            }
        }
        // Sort segments by base address for efficient binary search
        segments.sort_by_key(|s| s.base_addr);
        // Disjoint segments: the executor binary-searches them as disjoint and
        // DECODE keeps the later segment's word, so an overlap would give the
        // two different programs. Each segment ends below the private-input
        // region plus a word (checked above), so the end does not overflow.
        if segments.windows(2).any(|pair| {
            pair[0].base_addr + WORD_SIZE * pair[0].values.len() as u64 > pair[1].base_addr
        }) {
            return Err(ElfError::OverlappingSegments);
        }
        Ok(Self {
            entry_point,
            data: segments,
        })
    }
}

/// A function symbol from the ELF symbol table
#[derive(Debug, Clone)]
pub struct FunctionSymbol {
    /// Function name (may be mangled for Rust symbols)
    pub name: String,
    /// Start address
    pub address: u64,
    /// Function size in bytes
    pub size: u64,
}

/// Symbol table for mapping addresses to function names
#[derive(Debug, Default)]
pub struct SymbolTable {
    /// Functions sorted by address for binary search
    functions: Vec<FunctionSymbol>,
}

impl SymbolTable {
    /// Parse symbol table from ELF bytes.
    /// Returns an empty symbol table if parsing fails (non-fatal).
    pub fn parse(input: &[u8]) -> Self {
        Self::try_parse(input).unwrap_or_default()
    }

    /// Create a symbol table from a list of functions.
    /// Functions should be sorted by address.
    pub fn from_functions(functions: Vec<FunctionSymbol>) -> Self {
        Self { functions }
    }

    fn try_parse(input: &[u8]) -> Result<Self, ElfError> {
        let ehdr = ExecutableHeader::parse(input)?;

        let sh_offset = ehdr.e_shoff as usize;
        let sh_num = ehdr.e_shnum as usize;
        let sh_entsize = ehdr.e_shentsize as usize;

        if sh_offset == 0 || sh_num == 0 {
            return Ok(Self::default());
        }

        // Find .symtab, and record which sections are SHF_ALLOC (loaded at
        // runtime) — debug sections reuse .text addresses for local labels.
        let mut symtab_offset = 0usize;
        let mut symtab_size = 0usize;
        let mut strtab_index = 0u32;
        let mut section_is_alloc = vec![false; sh_num];

        #[allow(clippy::needless_range_loop)] // `i` also drives the offset arithmetic below
        for i in 0..sh_num {
            let offset = sh_offset
                .checked_add(i.checked_mul(sh_entsize).ok_or(ElfError::InvalidProgram)?)
                .ok_or(ElfError::InvalidProgram)?;

            if offset + SECTION_HEADER_SIZE > input.len() {
                continue;
            }

            // sh_type is at offset 4
            let sh_type = u32::from_le_bytes(
                input[offset + 4..offset + 8]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            );
            // sh_flags is at offset 8
            let sh_flags = u64::from_le_bytes(
                input[offset + 8..offset + 16]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            );
            section_is_alloc[i] = sh_flags & SHF_ALLOC != 0;

            if sh_type == SHT_SYMTAB && symtab_offset == 0 {
                // sh_offset at offset 24, sh_size at offset 32, sh_link at offset 40
                symtab_offset = u64::from_le_bytes(
                    input[offset + 24..offset + 32]
                        .try_into()
                        .map_err(|_| ElfError::Casting)?,
                ) as usize;
                symtab_size = u64::from_le_bytes(
                    input[offset + 32..offset + 40]
                        .try_into()
                        .map_err(|_| ElfError::Casting)?,
                ) as usize;
                strtab_index = u32::from_le_bytes(
                    input[offset + 40..offset + 44]
                        .try_into()
                        .map_err(|_| ElfError::Casting)?,
                );
            }
        }

        if symtab_offset == 0 || symtab_size == 0 {
            return Ok(Self::default());
        }

        // Get .strtab section (pointed to by sh_link)
        let strtab_section_offset = sh_offset
            .checked_add(
                (strtab_index as usize)
                    .checked_mul(sh_entsize)
                    .ok_or(ElfError::InvalidProgram)?,
            )
            .ok_or(ElfError::InvalidProgram)?;

        if strtab_section_offset + SECTION_HEADER_SIZE > input.len() {
            return Ok(Self::default());
        }

        let strtab_offset = u64::from_le_bytes(
            input[strtab_section_offset + 24..strtab_section_offset + 32]
                .try_into()
                .map_err(|_| ElfError::Casting)?,
        ) as usize;
        let strtab_size = u64::from_le_bytes(
            input[strtab_section_offset + 32..strtab_section_offset + 40]
                .try_into()
                .map_err(|_| ElfError::Casting)?,
        ) as usize;

        // Parse symbols
        let mut functions = Vec::new();
        let num_symbols = symtab_size / SYMBOL_ENTRY_SIZE;

        for i in 0..num_symbols {
            let sym_offset = symtab_offset
                .checked_add(
                    i.checked_mul(SYMBOL_ENTRY_SIZE)
                        .ok_or(ElfError::InvalidProgram)?,
                )
                .ok_or(ElfError::InvalidProgram)?;

            if sym_offset + SYMBOL_ENTRY_SIZE > input.len() {
                continue;
            }

            // Symbol entry layout (ELF64):
            // 0-3: st_name (index into strtab)
            // 4: st_info (type in lower 4 bits)
            // 5: st_other
            // 6-7: st_shndx
            // 8-15: st_value (address)
            // 16-23: st_size
            let st_name = u32::from_le_bytes(
                input[sym_offset..sym_offset + 4]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            ) as usize;
            let st_info = input[sym_offset + 4];
            let st_shndx = u16::from_le_bytes(
                input[sym_offset + 6..sym_offset + 8]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            ) as usize;
            let st_value = u64::from_le_bytes(
                input[sym_offset + 8..sym_offset + 16]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            );
            let st_size = u64::from_le_bytes(
                input[sym_offset + 16..sym_offset + 24]
                    .try_into()
                    .map_err(|_| ElfError::Casting)?,
            );

            // Reject symbols outside a loaded (SHF_ALLOC) section: debug
            // sections carry local labels (e.g. `.L0`) that reuse a real
            // .text address as a debug-info anchor, not a function boundary.
            if !section_is_alloc.get(st_shndx).copied().unwrap_or(false) {
                continue;
            }

            // Check if this is a function (STT_FUNC) or a NOTYPE symbol (common in ASM programs)
            // Filter out other types like STT_OBJECT, STT_SECTION, etc.
            let sym_type = st_info & 0x0f;
            let is_func = sym_type == STT_FUNC;
            let is_notype = sym_type == 0; // NOTYPE symbols, common in ASM programs

            if !is_func && !is_notype {
                continue;
            }

            // Skip symbols with zero address
            if st_value == 0 {
                continue;
            }

            // Get name from string table
            let name_offset = strtab_offset
                .checked_add(st_name)
                .ok_or(ElfError::InvalidProgram)?;
            if name_offset >= input.len() || name_offset >= strtab_offset + strtab_size {
                continue;
            }

            // Find null terminator
            let name_end = input[name_offset..]
                .iter()
                .position(|&b| b == 0)
                .map(|p| name_offset + p)
                .unwrap_or(input.len().min(strtab_offset + strtab_size));

            let name = String::from_utf8_lossy(&input[name_offset..name_end]).to_string();

            // Filter out mapping symbols ($x, $d, $t) and compiler-local
            // labels (.L0, .LBB3_2, ...) reused across unrelated addresses.
            if !name.is_empty() && !name.starts_with('$') && !name.starts_with('.') {
                functions.push(FunctionSymbol {
                    name,
                    address: st_value,
                    size: st_size,
                });
            }
        }

        // Sort by address for binary search
        functions.sort_by_key(|f| f.address);

        Ok(Self { functions })
    }

    /// Look up the function containing the given address.
    /// Returns None if no function contains this address.
    pub fn lookup(&self, address: u64) -> Option<&FunctionSymbol> {
        // Binary search for the function containing this address
        let idx = match self.functions.binary_search_by_key(&address, |f| f.address) {
            Ok(i) => i,            // Exact match on function start
            Err(0) => return None, // Address is before first function
            Err(i) => i - 1,       // Address is after functions[i-1].address
        };

        let func = &self.functions[idx];
        // Check if address is within function bounds
        // If size is 0, we accept any address >= start (common for ASM symbols)
        if func.size == 0 || address < func.address + func.size {
            Some(func)
        } else {
            None
        }
    }

    /// [`Self::lookup`] with the exclusive end of the range that resolves to the
    /// same symbol. Cap the size-end at the next symbol's start so a caller can
    /// cache the lookup without overlooking overlapping symbols.
    pub fn lookup_range(&self, address: u64) -> Option<(&FunctionSymbol, u64)> {
        let idx = match self.functions.binary_search_by_key(&address, |f| f.address) {
            Ok(i) => i,
            Err(0) => return None,
            Err(i) => i - 1,
        };
        let func = &self.functions[idx];
        let size_end = if func.size == 0 {
            u64::MAX
        } else {
            func.address + func.size
        };
        if address >= size_end {
            return None;
        }
        let next_start = self.functions.get(idx + 1).map_or(u64::MAX, |f| f.address);
        Some((func, size_end.min(next_start)))
    }

    /// Check if the symbol table is empty
    pub fn is_empty(&self) -> bool {
        self.functions.is_empty()
    }

    /// Get the number of functions in the symbol table
    pub fn len(&self) -> usize {
        self.functions.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::vm::memory::{MAX_PRIVATE_INPUT_SIZE, PRIVATE_INPUT_START_INDEX};

    /// Build a minimal valid RISC-V ET_EXEC ELF with a single PT_LOAD segment at
    /// `p_vaddr` of `p_memsz` bytes (all BSS: `p_filesz = 0`). Enough for `Elf::load`,
    /// which only parses the executable header + program headers.
    fn minimal_elf_with_segment(p_vaddr: u64, p_memsz: u64) -> Vec<u8> {
        let mut buf = vec![0u8; EXECUTABLE_HEADER_SIZE + PROGRAM_HEADER_SIZE];
        // e_ident
        buf[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
        buf[4] = ELF_64_BIT;
        buf[5] = ELF_LITTLE_ENDIAN;
        buf[6] = ELF_CURRENT_VERSION;
        buf[16..18].copy_from_slice(&ET_EXEC.to_le_bytes());
        buf[18..20].copy_from_slice(&EM_RISCV.to_le_bytes());
        buf[20..24].copy_from_slice(&1u32.to_le_bytes()); // e_version
        buf[24..32].copy_from_slice(&0x10000u64.to_le_bytes()); // e_entry (word-aligned)
        buf[32..40].copy_from_slice(&(EXECUTABLE_HEADER_SIZE as u64).to_le_bytes()); // e_phoff
        buf[52..54].copy_from_slice(&(EXECUTABLE_HEADER_SIZE as u16).to_le_bytes()); // e_ehsize
        buf[54..56].copy_from_slice(&(PROGRAM_HEADER_SIZE as u16).to_le_bytes()); // e_phentsize
        buf[56..58].copy_from_slice(&1u16.to_le_bytes()); // e_phnum
        // single program header
        let ph = EXECUTABLE_HEADER_SIZE;
        buf[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        buf[ph + 4..ph + 8].copy_from_slice(&PF_X.to_le_bytes());
        buf[ph + 16..ph + 24].copy_from_slice(&p_vaddr.to_le_bytes()); // p_vaddr
        buf[ph + 40..ph + 48].copy_from_slice(&p_memsz.to_le_bytes()); // p_memsz
        buf
    }

    #[test]
    fn rejects_segment_inside_private_input_region() {
        // An ELF data segment placed inside the reserved region would get a prover-chosen,
        // ELF-unbound genesis (private-input pages are non-preprocessed) — must be rejected.
        let elf = minimal_elf_with_segment(PRIVATE_INPUT_START_INDEX, 4);
        assert!(matches!(
            Elf::load(&elf),
            Err(ElfError::SegmentInPrivateInputRegion)
        ));
    }

    #[test]
    fn rejects_segment_with_overflowing_vaddr_span() {
        // p_vaddr + p_memsz overflows u64 → rejected explicitly as AddrTooLarge (not
        // saturated to u64::MAX and mis-reported, and no panic/wrap).
        let elf = minimal_elf_with_segment(0xFFFF_FFFF_FFFF_F000, 0x2000);
        assert!(matches!(Elf::load(&elf), Err(ElfError::AddrTooLarge)));
    }

    #[test]
    fn rejects_segment_straddling_region_start() {
        // Ends 4 bytes into the region → overlaps → rejected.
        let elf = minimal_elf_with_segment(PRIVATE_INPUT_START_INDEX - 4, 8);
        assert!(matches!(
            Elf::load(&elf),
            Err(ElfError::SegmentInPrivateInputRegion)
        ));
    }

    #[test]
    fn accepts_segment_below_region() {
        assert!(Elf::load(&minimal_elf_with_segment(0x10000, 4)).is_ok());
    }

    #[test]
    fn rejects_segment_at_max_size_boundary() {
        // The `[base, base+MAX)` byte cap ends here, but an honest max-size input (plus its
        // 4-byte length prefix) spills onto this page, so the verifier can classify it private.
        // It must therefore be rejected too — the reservation covers the full classifiable
        // span, not just `[base, base+MAX)`.
        let boundary = PRIVATE_INPUT_START_INDEX + MAX_PRIVATE_INPUT_SIZE;
        assert!(matches!(
            Elf::load(&minimal_elf_with_segment(boundary, 4)),
            Err(ElfError::SegmentInPrivateInputRegion)
        ));
    }

    /// An ELF of `segments` PT_LOAD headers `(p_offset, p_filesz, p_memsz)`,
    /// each at `0x10000`, executable, the file `body` bytes past the headers.
    fn elf_with_loads(segments: &[(u64, u64, u64)], body: usize) -> Vec<u8> {
        let mut buf = minimal_elf_with_segment(0x10000, 4);
        buf.truncate(EXECUTABLE_HEADER_SIZE);
        buf[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes()); // e_phnum
        for &(offset, filesz, memsz) in segments {
            let mut ph = vec![0u8; PROGRAM_HEADER_SIZE];
            ph[0..4].copy_from_slice(&PT_LOAD.to_le_bytes());
            ph[4..8].copy_from_slice(&PF_X.to_le_bytes());
            ph[8..16].copy_from_slice(&offset.to_le_bytes());
            ph[16..24].copy_from_slice(&0x10000u64.to_le_bytes());
            ph[32..40].copy_from_slice(&filesz.to_le_bytes());
            ph[40..48].copy_from_slice(&memsz.to_le_bytes());
            buf.extend_from_slice(&ph);
        }
        buf.resize(buf.len() + body, 0x13);
        buf
    }

    /// ★ A program-header table past the end of the file, or cut short in
    /// it, is refused, never read (the loader sliced the file at the header
    /// offset and panicked).
    #[test]
    fn a_header_table_outside_the_file_is_refused_not_read() {
        let mut far = minimal_elf_with_segment(0x10000, 4);
        far[32..40].copy_from_slice(&0xFFFF_FFFFu64.to_le_bytes()); // e_phoff
        let cut = minimal_elf_with_segment(0x10000, 4)[..EXECUTABLE_HEADER_SIZE + 20].to_vec();
        for (name, elf) in [("e_phoff past the file", far), ("cut in the header", cut)] {
            let loaded = std::panic::catch_unwind(|| Elf::load(&elf).map(|_| ()));
            assert!(
                matches!(loaded, Ok(Err(_))),
                "{name}: {:?}",
                loaded.map_err(|_| "panicked")
            );
        }
    }

    /// ★ The memory a program's segments ask for is bounded before any is
    /// built: a 120-byte file asking for ~4 GiB of zeros (the loader built a
    /// word for each), and 256 segments that each fit the bound alone but not
    /// together, are refused at once. A segment whose file bytes lie past
    /// the file, or with more file bytes than memory, is refused too.
    #[test]
    fn the_memory_the_segments_ask_for_is_bounded() {
        let start = std::time::Instant::now();
        let zeros = minimal_elf_with_segment(0x10000, 0xFE00_0000);
        assert!(Elf::load(&zeros).is_err(), "~4 GiB of zeros");
        let quarter = MAX_LOADED_BYTES / 128;
        let many = elf_with_loads(&[(0, 0, quarter); 256], 0);
        assert!(
            Elf::load(&many).is_err(),
            "256 segments past the bound together"
        );
        assert!(
            start.elapsed() < std::time::Duration::from_secs(1),
            "refused before building: {:?}",
            start.elapsed()
        );
        // The file's bytes start after the one header.
        let file = (EXECUTABLE_HEADER_SIZE + PROGRAM_HEADER_SIZE) as u64;
        let past_file = elf_with_loads(&[(file + 0x1000, 8, 8)], 16);
        assert!(Elf::load(&past_file).is_err(), "file bytes past the file");
        let more_file_than_memory = elf_with_loads(&[(file, 8, 4)], 16);
        assert!(
            Elf::load(&more_file_than_memory).is_err(),
            "p_filesz > p_memsz"
        );
        let honest = elf_with_loads(&[(file, 8, 16)], 8);
        let loaded = Elf::load(&honest).expect("an honest segment");
        assert_eq!(loaded.data[0].values, vec![0x1313_1313, 0x1313_1313, 0, 0]);
    }

    /// ★ Entry point 0 is the halted state: such a program would end before
    /// its first instruction, as a success.
    #[test]
    fn entry_point_zero_is_refused() {
        let mut elf = minimal_elf_with_segment(0x10000, 4);
        elf[24..32].copy_from_slice(&0u64.to_le_bytes());
        assert!(Elf::load(&elf).is_err());
    }

    /// An ELF of BSS segments `(p_vaddr, p_memsz, executable)`.
    fn elf_with_segments_at(segments: &[(u64, u64, bool)]) -> Vec<u8> {
        let mut buf = minimal_elf_with_segment(0x10000, 4);
        buf.truncate(EXECUTABLE_HEADER_SIZE);
        buf[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes()); // e_phnum
        for &(vaddr, memsz, executable) in segments {
            let mut ph = vec![0u8; PROGRAM_HEADER_SIZE];
            ph[0..4].copy_from_slice(&PT_LOAD.to_le_bytes());
            ph[4..8].copy_from_slice(&(if executable { PF_X } else { 0 }).to_le_bytes());
            ph[16..24].copy_from_slice(&vaddr.to_le_bytes());
            ph[40..48].copy_from_slice(&memsz.to_le_bytes());
            buf.extend_from_slice(&ph);
        }
        buf
    }

    /// ★ pc 0 is the halted state, with no rule in the AIR: an executable
    /// segment holding address 0 is refused (the executor and the verifier
    /// load through here), so no jump to 0 finds an instruction. Data at 0
    /// is no pc and loads.
    #[test]
    fn an_executable_segment_at_address_zero_is_refused() {
        assert!(matches!(
            Elf::load(&elf_with_segments_at(&[(0, 8, true)])),
            Err(ElfError::ExecutableSegmentAtZero)
        ));
        assert!(Elf::load(&elf_with_segments_at(&[(0, 8, false)])).is_ok());
        assert!(Elf::load(&elf_with_segments_at(&[(4, 8, true)])).is_ok());
    }

    /// ★ Overlapping segments are refused, whatever their flags: the
    /// executor binary-searches the segments as disjoint and DECODE keeps
    /// the later one's word. Adjacent segments load, and so does a segment
    /// whose last word is partly past its size.
    #[test]
    fn overlapping_segments_are_refused() {
        for (name, segments) in [
            ("one word shared", [(0x10000, 8, true), (0x10004, 8, true)]),
            ("data over code", [(0x10000, 16, true), (0x10008, 4, false)]),
            ("same base", [(0x10000, 4, false), (0x10000, 4, false)]),
            (
                "a rounded-up word",
                [(0x10000, 5, true), (0x10004, 4, true)],
            ),
        ] {
            assert!(
                matches!(
                    Elf::load(&elf_with_segments_at(&segments)),
                    Err(ElfError::OverlappingSegments)
                ),
                "{name}"
            );
        }
        let adjacent = Elf::load(&elf_with_segments_at(&[
            (0x10008, 8, false),
            (0x10000, 5, true),
        ]))
        .expect("adjacent segments");
        assert_eq!(
            adjacent
                .data
                .iter()
                .map(|s| s.base_addr)
                .collect::<Vec<_>>(),
            vec![0x10000, 0x10008]
        );
    }

    #[test]
    fn rejects_segment_far_above_region() {
        // Any segment reaching at/above the private-input base is rejected — nothing
        // legitimate loads that high (ELF is low; stack/private input are runtime).
        let high = PRIVATE_INPUT_START_INDEX + MAX_PRIVATE_INPUT_SIZE + (16 << 20);
        assert!(matches!(
            Elf::load(&minimal_elf_with_segment(high, 4)),
            Err(ElfError::SegmentInPrivateInputRegion)
        ));
    }
}
