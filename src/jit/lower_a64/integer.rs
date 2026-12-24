use super::{A64Lowerer, Reg};
use crate::ir::{Input, IntegerOp, Width};

impl A64Lowerer {
    fn load_integer(&mut self, dst: Reg, source: u8, input: Input) {
        match input {
            Input::Word => self.load_gp32(dst, source),
            Input::SignedWord => {
                self.load_gp32(dst, source);
                self.a.movsx32_rr(dst, dst);
            }
            Input::Doubleword => self.load_gp(dst, source),
        }
    }

    pub(super) fn emit_integer(&mut self, op: IntegerOp, rd: u8, rn: u8, rm: u8) {
        let (input, output) = op.widths();
        self.load_integer(Reg::Rax, rm, input);
        let result = match op {
            IntegerOp::MultiplyAccumulate {
                accumulator,
                subtract,
                ..
            } => {
                self.load_integer(Reg::Rcx, rn, input);
                self.a.imul_rr(Reg::Rax, Reg::Rcx);
                if subtract {
                    self.load_gp(Reg::Rdx, accumulator);
                    self.a.sub_rr(Reg::Rdx, Reg::Rax);
                    Reg::Rdx
                } else {
                    if accumulator != 31 {
                        self.load_gp(Reg::Rdx, accumulator);
                        self.a.add_rr(Reg::Rax, Reg::Rdx);
                    }
                    Reg::Rax
                }
            }
            IntegerOp::Extract { lsb, .. } => {
                if lsb != 0 {
                    self.a.shr_ri(Reg::Rax, lsb);
                    self.load_integer(Reg::Rcx, rn, input);
                    self.a.shl_ri(Reg::Rcx, output.bits() - lsb);
                    self.a.or_rr(Reg::Rax, Reg::Rcx);
                }
                Reg::Rax
            }
        };
        match output {
            Width::W32 => self.store_gp32(rd, result),
            Width::W64 => self.store_gp(rd, result),
        }
    }
}
