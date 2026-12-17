//! Outlined i386 page walk for the translated module's cache-miss path.
use crate::abi::{addr::NULL_LIMIT, cpu, page_tlb};
use wasm_encoder::{BlockType, Function, Instruction as W, MemArg, ValType};

pub const ALLOW_MMIO: i32 = 4;
pub const USE_TLB: i32 = 8;

fn mem(offset: u32) -> MemArg {
    MemArg {
        offset: offset as u64,
        align: 2,
        memory_index: 0,
    }
}

fn mem_byte() -> MemArg {
    MemArg {
        offset: 0,
        align: 0,
        memory_index: 0,
    }
}

/// (cpu, first, last-inclusive, requested permissions and mode) -> route.
/// Returns 0 for RAM, 1 for MMIO, or -1 with the first failing linear
/// address recorded in cpu::FAULT_ADDR. The caller delivers the x86 fault.
pub fn generate() -> Function {
    const CPU: u32 = 0;
    const ADDRESS: u32 = 1;
    const LAST: u32 = 2;
    const MODE: u32 = 3;
    const DIRECTORY: u32 = 4;
    const RAM: u32 = 5;
    const PERM: u32 = 6;
    const PDE: u32 = 7;
    const PTE: u32 = 8;
    const ROUTE: u32 = 9;
    const TLB: u32 = 10;
    const FIRST: u32 = 11;
    const FRAME: i32 = !0xfff;
    let mut f = Function::new([(8, ValType::I32)]);
    macro_rules! emit {
        ($($inst:expr),+ $(,)?) => { $(f.instruction(&$inst);)+ };
    }
    // Every invalid range jumps out of the validation body to one fault return.
    emit!(
        W::LocalGet(CPU),
        W::I32Load(mem(cpu::PAGE_DIRECTORY)),
        W::LocalSet(DIRECTORY),
        W::LocalGet(CPU),
        W::I32Load(mem(cpu::PAGE_RAM_SIZE)),
        W::LocalSet(RAM),
        W::LocalGet(MODE),
        W::I32Const(3),
        W::I32And,
        W::LocalSet(PERM),
        W::LocalGet(MODE),
        W::I32Const(USE_TLB),
        W::I32And,
        W::If(BlockType::Empty),
        W::LocalGet(CPU),
        W::I32Load(mem(cpu::PAGE_TLB)),
        W::LocalSet(TLB),
        W::End,
        W::LocalGet(ADDRESS),
        W::LocalSet(FIRST),
        W::Block(BlockType::Empty),
        W::LocalGet(LAST),
        W::LocalGet(ADDRESS),
        W::I32LtU,
        W::LocalGet(DIRECTORY),
        W::LocalGet(RAM),
        W::I32GeU,
        W::I32Or,
        W::BrIf(0),
        W::Loop(BlockType::Empty),
        W::LocalGet(ADDRESS),
        W::LocalGet(RAM),
        W::I32GeU,
    );
    if NULL_LIMIT != 0 {
        emit!(
            W::LocalGet(ADDRESS),
            W::I32Const(NULL_LIMIT as i32),
            W::I32LtU,
            W::I32Or
        );
    }
    emit!(
        W::BrIf(1),
        // PDE Present/RW and regular 4 KiB pages only.
        W::LocalGet(DIRECTORY),
        W::LocalGet(ADDRESS),
        W::I32Const(22),
        W::I32ShrU,
        W::I32Const(2),
        W::I32Shl,
        W::I32Add,
        W::I32Load(mem(0)),
        W::LocalTee(PDE),
        W::LocalGet(PERM),
        W::I32Const(0x80),
        W::I32Or,
        W::I32And,
        W::LocalGet(PERM),
        W::I32Ne,
        W::LocalGet(PDE),
        W::I32Const(FRAME),
        W::I32And,
        W::LocalTee(PDE),
        W::LocalGet(RAM),
        W::I32GeU,
        W::I32Or,
        W::BrIf(1),
        W::LocalGet(PDE),
        W::LocalGet(ADDRESS),
        W::I32Const(10),
        W::I32ShrU,
        W::I32Const(0xffc),
        W::I32And,
        W::I32Add,
        W::I32Load(mem(0)),
        W::LocalTee(PTE),
        W::LocalGet(PERM),
        W::I32And,
        W::LocalGet(PERM),
        W::I32Ne,
        W::BrIf(1),
        W::LocalGet(PTE),
        W::I32Const(FRAME),
        W::I32And,
        W::LocalTee(PTE),
        W::LocalGet(ADDRESS),
        W::I32Const(FRAME),
        W::I32And,
        W::I32Ne,
        W::If(BlockType::Empty),
        W::LocalGet(PTE),
        W::LocalGet(RAM),
        W::I32LtU,
        W::LocalGet(MODE),
        W::I32Const(ALLOW_MMIO),
        W::I32And,
        W::I32Eqz,
        W::I32Or,
        W::LocalGet(CPU),
        W::I32Load(mem(cpu::PAGE_HAS_MMIO)),
        W::I32Eqz,
        W::I32Or,
        W::BrIf(2),
        W::I32Const(1),
        W::LocalSet(ROUTE),
        W::Else,
        // Only the managed, contiguous tables can grant persistent access.
        W::LocalGet(TLB),
        W::If(BlockType::Empty),
        W::LocalGet(PDE),
        W::LocalGet(DIRECTORY),
        W::I32Const(0x1000),
        W::I32Add,
        W::LocalGet(ADDRESS),
        W::I32Const(22),
        W::I32ShrU,
        W::I32Const(12),
        W::I32Shl,
        W::I32Add,
        W::I32Eq,
        // Admit a whole page only after proving it fits in guest RAM.
        W::LocalGet(PTE),
        W::I32Const(0xfff),
        W::I32Or,
        W::LocalGet(RAM),
        W::I32LtU,
        W::I32And,
        W::If(BlockType::Empty),
        W::LocalGet(TLB),
        W::LocalGet(ADDRESS),
        W::I32Const(12),
        W::I32ShrU,
        W::I32Add,
        // Grant writes only for validated writes outside the table reservation.
        // A store to a table page must keep going through the walk to flush the cache.
        W::I32Const(page_tlb::READ | page_tlb::WRITE),
        W::I32Const(page_tlb::READ),
        W::LocalGet(PERM),
        W::I32Const(2),
        W::I32And,
        W::LocalGet(PTE),
        W::LocalGet(DIRECTORY),
        W::I32Sub,
        W::I32Const(page_tlb::TABLE_BYTES as i32),
        W::I32GeU,
        W::I32Const(1),
        W::I32Shl,
        W::I32And,
        W::Select,
        W::I32Store8(mem_byte()),
        W::End,
        W::End,
        W::End,
        // Continue at the first byte of the next page when the span crosses it.
        W::LocalGet(ADDRESS),
        W::I32Const(12),
        W::I32ShrU,
        W::LocalGet(LAST),
        W::I32Const(12),
        W::I32ShrU,
        W::I32Eq,
        W::If(BlockType::Empty),
        W::LocalGet(TLB),
        W::I32Eqz,
        W::I32Eqz,
        W::LocalGet(PERM),
        W::I32Const(3),
        W::I32Eq,
        W::I32And,
        W::LocalGet(LAST),
        W::LocalGet(DIRECTORY),
        W::I32GeU,
        W::I32And,
        W::LocalGet(FIRST),
        W::LocalGet(DIRECTORY),
        W::I32Const(page_tlb::TABLE_BYTES as i32),
        W::I32Add,
        W::I32LtU,
        W::I32And,
        W::If(BlockType::Empty),
        W::LocalGet(TLB),
        W::I32Const(0),
        W::I32Const(page_tlb::DENSE_BYTES as i32),
        W::MemoryFill(0),
        W::End,
        W::LocalGet(ROUTE),
        W::Return,
        W::End,
        W::LocalGet(ADDRESS),
        W::I32Const(FRAME),
        W::I32And,
        W::I32Const(0x1000),
        W::I32Add,
        W::LocalSet(ADDRESS),
        W::Br(0),
        W::End,
        W::End,
        W::LocalGet(CPU),
        W::LocalGet(ADDRESS),
        W::I32Store(mem(cpu::FAULT_ADDR)),
        W::I32Const(-1),
        W::End,
    );
    f
}
