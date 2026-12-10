//! Which interpreter runs the guest: the reference [`Executor`] or the
//! [`FastExecutor`], named by `LAMBDA_VM_EXEC_ENGINE` (`reference` or `fast`;
//! [`EngineKind::from_env`] reads unset as `reference`, while the block prove
//! picks its own default, the fast engine in record mode). Both write the same
//! logs and publish the same window-start memory; [`Engine`] gives a caller one
//! type for either.
use super::{
    execution::{Executor, ExecutorError, ReturnValues},
    fast::FastExecutor,
    history::{HistExtra, HistoryFinal, WindowHistory, WordHistoryFinal},
    logs::Log,
    memory::{GuestMemory, MemorySnapshot},
    registers::Registers,
};
use crate::elf::Elf;

/// The knob that picks the engine.
pub const ENGINE_KNOB: &str = "LAMBDA_VM_EXEC_ENGINE";
/// Translate the fast engine's lean stream on Linux x86-64. Default off.
pub const AOT_KNOB: &str = "LAMBDA_VM_EXEC_AOT";

/// [`AOT_KNOB`] set: the fast engine's lean stream translated.
pub fn lean_stream_translated() -> bool {
    std::env::var(AOT_KNOB).as_deref() == Ok("1")
}

/// An interpreter of the guest.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EngineKind {
    /// [`Executor`]: the reference, which defines a run.
    Reference,
    /// [`FastExecutor`]: the tight interpreter.
    Fast,
}

impl EngineKind {
    /// The engine a knob value names: unset or empty, the reference; `reference`
    /// or `fast`; anything else is refused, naming the value.
    pub fn from_value(value: Option<&str>) -> Result<Self, String> {
        match value.map(str::trim) {
            None | Some("") | Some("reference") => Ok(Self::Reference),
            Some("fast") => Ok(Self::Fast),
            Some(other) => Err(format!(
                "{ENGINE_KNOB}={other:?}: expected `reference` or `fast`"
            )),
        }
    }

    /// [`EngineKind::from_value`] of the knob.
    pub fn from_env() -> Result<Self, String> {
        Self::from_value(std::env::var(ENGINE_KNOB).ok().as_deref())
    }

    /// The knob value naming this engine.
    pub fn name(self) -> &'static str {
        match self {
            Self::Reference => "reference",
            Self::Fast => "fast",
        }
    }
}

/// A run on either engine.
pub enum Engine {
    Reference(Box<Executor>),
    Fast(Box<FastExecutor>),
}

impl Engine {
    /// A run of `program` on `private_inputs` on the engine `kind`.
    pub fn new(
        kind: EngineKind,
        program: &Elf,
        private_inputs: Vec<u8>,
    ) -> Result<Self, ExecutorError> {
        Ok(match kind {
            EngineKind::Reference => {
                Self::Reference(Box::new(Executor::new(program, private_inputs)?))
            }
            EngineKind::Fast => {
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                if lean_stream_translated() {
                    return Ok(Self::Fast(Box::new(FastExecutor::with_translation(
                        program,
                        private_inputs,
                    )?)));
                }
                Self::Fast(Box::new(FastExecutor::new(program, private_inputs)?))
            }
        })
    }

    /// A run that takes windows by the checkpoint pass
    /// ([`Engine::advance_stamps`]) before its own. On Linux x86-64 the fast
    /// engine always translates the pass (the interpreter where its image
    /// does not build), and its lean stream as `translate_lean` says;
    /// elsewhere, and on the reference, [`Engine::new`]'s engine.
    pub fn with_checkpoint_pass(
        kind: EngineKind,
        program: &Elf,
        private_inputs: Vec<u8>,
        translate_lean: bool,
    ) -> Result<Self, ExecutorError> {
        #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
        if kind == EngineKind::Fast {
            return Ok(Self::Fast(Box::new(if translate_lean {
                FastExecutor::with_translation(program, private_inputs)?
            } else {
                FastExecutor::with_translated_stamps(program, private_inputs)?
            })));
        }
        let _ = translate_lean;
        Self::new(kind, program, private_inputs)
    }

    /// Which engine this is.
    pub fn kind(&self) -> EngineKind {
        match self {
            Self::Reference(_) => EngineKind::Reference,
            Self::Fast(_) => EngineKind::Fast,
        }
    }

    /// At most `limit` cycles, their logs lent; `None` once finished.
    pub fn resume_with_limit(&mut self, limit: usize) -> Result<Option<&[Log]>, ExecutorError> {
        match self {
            Self::Reference(e) => e.resume_with_limit(limit),
            Self::Fast(e) => e.resume_with_limit(limit),
        }
    }

    /// At most `limit` cycles, their logs handed out; `None` once finished.
    pub fn resume_owned(&mut self, limit: usize) -> Result<Option<Vec<Log>>, ExecutorError> {
        match self {
            Self::Reference(e) => e.resume_owned(limit),
            Self::Fast(e) => e.resume_owned(limit),
        }
    }

    /// Turns the fast engine's history mode on
    /// ([`FastExecutor::enable_history`]); the reference has none.
    pub fn enable_history(&mut self) -> Result<(), ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "history mode needs the fast engine".into(),
            )),
            Self::Fast(e) => e.enable_history(),
        }
    }

    /// [`FastExecutor::resume_history`].
    pub fn resume_history(
        &mut self,
        limit: usize,
    ) -> Result<Option<(Vec<Log>, WindowHistory)>, ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "history mode needs the fast engine".into(),
            )),
            Self::Fast(e) => e.resume_history(limit),
        }
    }

    /// [`FastExecutor::take_history_final`].
    pub fn take_history_final(&mut self) -> Option<HistoryFinal> {
        match self {
            Self::Reference(_) => None,
            Self::Fast(e) => e.take_history_final(),
        }
    }

    /// Turns the fast engine's word history on
    /// ([`FastExecutor::enable_word_history`]); the reference has none.
    pub fn enable_word_history(&mut self) -> Result<(), ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "the word history needs the fast engine".into(),
            )),
            Self::Fast(e) => e.enable_word_history(),
        }
    }

    /// [`FastExecutor::resume_word_history`].
    pub fn resume_word_history(
        &mut self,
        limit: usize,
    ) -> Result<Option<(Vec<Log>, WindowHistory)>, ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "the word history needs the fast engine".into(),
            )),
            Self::Fast(e) => e.resume_word_history(limit),
        }
    }

    /// Turns the fast engine's lean stream on
    /// ([`FastExecutor::enable_lean_stream`]); the reference has none.
    pub fn enable_lean_stream(&mut self) -> Result<(), ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "the lean stream needs the fast engine".into(),
            )),
            Self::Fast(e) => {
                e.enable_lean_stream()?;
                #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
                if e.translated_code_bytes() > 0 {
                    eprintln!(
                        "BLOCK EXECUTOR AOT: {} native code bytes",
                        e.translated_code_bytes()
                    );
                }
                Ok(())
            }
        }
    }

    /// [`FastExecutor::resume_word_lean`].
    pub fn resume_word_lean(
        &mut self,
        limit: usize,
    ) -> Result<Option<(usize, WindowHistory)>, ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "the lean stream needs the fast engine".into(),
            )),
            Self::Fast(e) => e.resume_word_lean(limit),
        }
    }

    /// [`FastExecutor::advance_stamps`]: the checkpoint pass. The reference
    /// has none.
    pub fn advance_stamps(&mut self, limit: usize) -> Result<usize, ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "the checkpoint pass needs the fast engine".into(),
            )),
            Self::Fast(e) => e.advance_stamps(limit),
        }
    }

    /// The native code the engine runs, in bytes: its state or lean
    /// stream's image and its checkpoint pass's image (0: the interpreter).
    pub fn translated_images(&self) -> (usize, usize) {
        match self {
            #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
            Self::Fast(e) => e.translated_images(),
            _ => (0, 0),
        }
    }

    /// PoC closed ranges: [`FastExecutor::closedr_restart_clock`].
    pub fn closedr_restart_clock(&mut self) -> Result<(), ExecutorError> {
        match self {
            Self::Reference(_) => Err(ExecutorError::History(
                "closed ranges need the fast engine".into(),
            )),
            Self::Fast(e) => e.closedr_restart_clock(),
        }
    }

    /// PoC closed ranges: [`FastExecutor::closedr_stamped_pages`].
    pub fn closedr_stamped_pages(&self) -> Option<Vec<u64>> {
        match self {
            Self::Reference(_) => None,
            Self::Fast(e) => e.closedr_stamped_pages(),
        }
    }

    /// [`FastExecutor::history_registers`].
    pub fn history_registers(&self) -> Option<crate::vm::history::RegisterCells> {
        match self {
            Self::Reference(_) => None,
            Self::Fast(e) => e.history_registers(),
        }
    }

    /// [`FastExecutor::take_word_history_final`].
    pub fn take_word_history_final(&mut self) -> Option<WordHistoryFinal> {
        match self {
            Self::Reference(_) => None,
            Self::Fast(e) => e.take_word_history_final(),
        }
    }

    /// [`FastExecutor::recycle_extras`] (the reference keeps no history).
    pub fn recycle_extras(&mut self, buffer: Vec<HistExtra>) {
        if let Self::Fast(e) = self {
            e.recycle_extras(buffer);
        }
    }

    /// Gives back a handed-out window's buffer for the next window.
    pub fn recycle(&mut self, buffer: Vec<Log>) {
        match self {
            Self::Reference(e) => e.recycle(buffer),
            Self::Fast(e) => e.recycle(buffer),
        }
    }

    /// The memory as it is now.
    pub fn snapshot(&mut self) -> MemorySnapshot {
        match self {
            Self::Reference(e) => e.memory().snapshot(),
            Self::Fast(e) => e.snapshot(),
        }
    }

    /// The bytes the run's memory takes on the heap.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Self::Reference(e) => e.memory().heap_bytes(),
            Self::Fast(e) => e.memory().heap_bytes(),
        }
    }

    /// Current program counter (0 once halted).
    pub fn pc(&self) -> u64 {
        match self {
            Self::Reference(e) => e.pc(),
            Self::Fast(e) => e.pc(),
        }
    }

    /// Current register state.
    pub fn registers(&self) -> Registers {
        match self {
            Self::Reference(e) => e.registers().clone(),
            Self::Fast(e) => e.registers(),
        }
    }

    /// The bytes committed so far.
    pub fn public_output(&self) -> &[u8] {
        match self {
            Self::Reference(e) => GuestMemory::public_output(e.memory()),
            Self::Fast(e) => e.memory().public_output_bytes(),
        }
    }

    /// The return values (after the run has finished).
    pub fn finish(self) -> Result<ReturnValues, ExecutorError> {
        match self {
            Self::Reference(e) => e.finish(),
            Self::Fast(e) => e.finish(),
        }
    }
}
