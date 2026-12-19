//! The concrete lowering of the value-blind K / C body: [`kc_body::KcBuild`] for
//! [`LfmBuilder`]. Wires are the builder's handles, an extension literal is its field element;
//! each operation is the builder's own, so a body emitted through this impl is the legacy
//! emitter's instruction for instruction (the stage-2 gate checks it on real blocks).

use kc_body::{Code, ConstUse, KcBuild};

use crate::tables::types::{FE, FEE, GoldilocksExtension};

use super::builder::{Ext, Felt, LfmBuilder};

fn code_fee(c: Code) -> FEE {
    match c {
        Code::Zero => FEE::zero(),
        Code::One => FEE::one(),
        Code::Value(v) => FE::from(v).to_extension::<GoldilocksExtension>(),
        Code::NewtonScale(j) => super::whir_poly::newton_step_constants(j as usize)[0],
        Code::NewtonShift(j) => super::whir_poly::newton_step_constants(j as usize)[1],
    }
}

impl KcBuild for LfmBuilder {
    type Felt = Felt;
    type Ext = Ext;
    type LitExt = FEE;

    fn eadd(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::eadd(self, a, b)
    }
    fn esub(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::esub(self, a, b)
    }
    fn emul(&mut self, a: Ext, b: Ext) -> Ext {
        LfmBuilder::emul(self, a, b)
    }
    fn emul_add(&mut self, a: Ext, b: Ext, c: Ext) -> Ext {
        LfmBuilder::emul_add(self, a, b, c)
    }
    #[track_caller]
    fn ext_lit(&mut self, v: FEE) -> Ext {
        LfmBuilder::ext_lit(self, &v)
    }
    /// The request goes through the pool as before (its census and its layout unchanged); a
    /// decision the pool contradicts is an internal error, not an accepted program.
    #[track_caller]
    fn ext_const_use(&mut self, c: ConstUse<FEE>) -> Ext {
        match c {
            ConstUse::Release(addr, v) => {
                let e = self.ext_const(&v);
                assert_eq!(
                    e.addr().0,
                    addr,
                    "a pooled request resolved off its decision (release row)"
                );
                e
            }
            ConstUse::Fresh(v) => {
                let first = self.next_addr();
                let e = self.ext_const(&v);
                assert!(
                    e.addr().0 >= first,
                    "a pooled request resolved off its decision (fresh row)"
                );
                e
            }
            ConstUse::Interned(v) => self.ext_const(&v),
        }
    }
    #[track_caller]
    fn ext_code(&mut self, c: Code) -> Ext {
        self.ext_const(&code_fee(c))
    }
    fn enter(&mut self, label: &'static str) {
        super::builder::census_hook::mark(label, true);
    }
    fn leave(&mut self, label: &'static str) {
        super::builder::census_hook::mark(label, false);
    }
}
