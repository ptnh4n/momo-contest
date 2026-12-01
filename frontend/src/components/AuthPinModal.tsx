"use client";

import * as React from "react";
import { motion, AnimatePresence } from "framer-motion";
import { Fingerprint, Lock, ScanFace, ShieldCheck } from "lucide-react";
import { toast } from "sonner";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { Input } from "@/components/ui/input";
import {
  confirmDraftTransaction,
  type ConfirmApiResponse,
  type ContactView,
  type DraftObject,
} from "@/services/demoService";
import { formatVnd } from "@/components/PaymentConfirmCard";

export interface AuthPinModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  draft: DraftObject | null;
  contacts?: ContactView[];
  onConfirmSuccess: (res: ConfirmApiResponse) => void;
  onConfirmExecute?: (
    txId: string,
    pinCode: string,
    saveAlias: boolean
  ) => Promise<ConfirmApiResponse>;
}

const BIOMETRIC_DEMO_PIN = "123456";

/**
 * AuthPinModal — Xác thực giao dịch bằng mã PIN 6 số hoặc mô phỏng Quét vân tay / FaceID.
 * Mặc định tích chọn lưu biệt danh cho người nhận mới qua chat trực tiếp (cả PIN & sinh trắc học),
 * bỏ checkbox khi tài khoản đã có trong danh bạ và luôn khóa chặn tuyệt đối cho OCR_RECEIPT (NO_OCR_ALIAS).
 */
export function AuthPinModal({
  open,
  onOpenChange,
  draft,
  contacts = [],
  onConfirmSuccess,
  onConfirmExecute,
}: AuthPinModalProps) {
  const [pin, setPin] = React.useState("");
  const isExistingContact = Boolean(
    draft &&
      (draft.source_type === "CHAT_CONTACT" ||
        contacts.some(
          (c) =>
            c.account_number === draft.recipient_account &&
            (!draft.bank_code ||
              c.bank_code.toUpperCase() === draft.bank_code.toUpperCase())
        ))
  );
  const suggestedAlias =
    !draft || draft.source_type === "OCR_RECEIPT" || isExistingContact
      ? null
      : draft.suggested_alias;
  const [aliasOverride, setAliasOverride] = React.useState<{
    txId: string;
    checked: boolean;
  } | null>(null);
  const saveAlias =
    Boolean(suggestedAlias) &&
    (aliasOverride !== null && aliasOverride.txId === draft?.tx_id
      ? aliasOverride.checked
      : true);
  const [isSubmitting, setIsSubmitting] = React.useState(false);
  const [isScanning, setIsScanning] = React.useState(false);

  const handleDialogOpenChange = (next: boolean) => {
    if (isScanning || isSubmitting) return;
    if (!next) {
      setPin("");
      setAliasOverride(null);
      setIsSubmitting(false);
      setIsScanning(false);
    }
    onOpenChange(next);
  };

  const executeConfirm = async (pinCode: string, persistAlias = false) => {
    if (!draft || isSubmitting) return;
    setIsSubmitting(true);
    try {
      const executor = onConfirmExecute ?? confirmDraftTransaction;
      const res = await executor(draft.tx_id, pinCode, persistAlias);
      toast.success(
        `Chuyển ${formatVnd(draft.amount)} thành công. Số dư mới: ${formatVnd(res.new_balance)}`
      );
      if (res.alias_saved) {
        toast.success(`Đã lưu biệt danh “${res.alias_saved}”.`);
      }
      onConfirmSuccess(res);
      setPin("");
      setAliasOverride(null);
      onOpenChange(false);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Xác thực giao dịch thất bại";
      toast.error(msg);
    } finally {
      setIsSubmitting(false);
      setIsScanning(false);
    }
  };

  const handlePinSubmit = async (e: React.FormEvent) => {
    e.preventDefault();
    if (pin.length !== 6) {
      toast.error("Vui lòng nhập đủ 6 chữ số mã PIN");
      return;
    }
    await executeConfirm(pin, saveAlias);
  };

  const handleBiometricScan = async () => {
    if (!draft || isSubmitting || isScanning) return;
    setIsScanning(true);
    await new Promise((resolve) => setTimeout(resolve, 1000));
    await executeConfirm(BIOMETRIC_DEMO_PIN, saveAlias);
  };

  return (
    <Dialog open={open} onOpenChange={handleDialogOpenChange}>
      <DialogContent className="border-pink-400/25">
        <DialogHeader>
          <div className="bubble-pill-primary mx-auto mb-1.5 flex size-12 items-center justify-center text-white">
            <Lock className="size-5" />
          </div>
          <DialogTitle>Xác thực Lá chắn Giao dịch</DialogTitle>
          <DialogDescription>
            {draft ? (
              <span className="mt-1 inline-block leading-relaxed text-slate-300">
                {draft.recipient_name} ·{" "}
                <span className="font-mono text-pink-200">
                  {draft.recipient_account}
                </span>{" "}
                ·{" "}
                <strong className="font-mono text-emerald-300">
                  {formatVnd(draft.amount)}
                </strong>
              </span>
            ) : (
              "Nhập mã PIN 6 số hoặc xác thực sinh trắc học"
            )}
          </DialogDescription>
        </DialogHeader>

        <AnimatePresence mode="wait">
          {isScanning ? (
            <motion.div
              key="scanning"
              initial={{ opacity: 0, scale: 0.94 }}
              animate={{ opacity: 1, scale: 1 }}
              exit={{ opacity: 0, scale: 0.94 }}
              className="flex flex-col items-center justify-center gap-3.5 py-6"
            >
              <div className="relative flex size-24 items-center justify-center rounded-[26px] border border-pink-400/45 bg-[#D82D8B]/15 shadow-[0_0_32px_rgba(216,45,139,0.32)]">
                <motion.div
                  className="absolute inset-0 rounded-[26px] border-2 border-emerald-400/60"
                  animate={{ scale: [1, 1.16, 1], opacity: [0.85, 0.2, 0.85] }}
                  transition={{
                    duration: 1,
                    repeat: Infinity,
                    ease: "easeInOut",
                  }}
                />
                <motion.div
                  className="absolute left-3 right-3 h-0.5 bg-gradient-to-r from-transparent via-pink-300 to-transparent shadow-[0_0_12px_#d82d8b]"
                  animate={{ y: [-26, 26, -26] }}
                  transition={{
                    duration: 0.9,
                    repeat: Infinity,
                    ease: "easeInOut",
                  }}
                />
                <Fingerprint className="size-11 text-pink-300" />
              </div>
              <p className="text-xs font-semibold text-pink-200">
                Đang xác thực sinh trắc học &amp; khóa lá chắn...
              </p>
            </motion.div>
          ) : (
            <motion.form
              key="pin-form"
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              exit={{ opacity: 0 }}
              onSubmit={handlePinSubmit}
              className="space-y-3.5"
            >
              <div className="space-y-1.5">
                <Input
                  type="password"
                  inputMode="numeric"
                  pattern="[0-9]*"
                  maxLength={6}
                  autoFocus
                  placeholder="Nhập mã PIN 6 số (demo: 123456)"
                  value={pin}
                  onChange={(e) =>
                    setPin(e.target.value.replace(/\D/g, "").slice(0, 6))
                  }
                  disabled={isSubmitting}
                  className="h-12 text-center font-mono text-lg tracking-[0.45em] placeholder:font-sans placeholder:text-xs placeholder:tracking-normal"
                />
              </div>

              {suggestedAlias && (
                <label className="flex items-center gap-2.5 rounded-2xl border border-white/10 bg-white/[0.03] px-3 py-2 text-xs text-slate-200 cursor-pointer">
                  <input
                    type="checkbox"
                    checked={saveAlias}
                    onChange={(event) => {
                      if (draft) {
                        setAliasOverride({
                          txId: draft.tx_id,
                          checked: event.target.checked,
                        });
                      }
                    }}
                    disabled={isSubmitting}
                    className="size-4 accent-[#D82D8B]"
                  />
                  <span>
                    Lưu người nhận với biệt danh “{suggestedAlias}” sau khi xác
                    thực
                  </span>
                </label>
              )}

              <Button
                type="submit"
                className="w-full"
                disabled={isSubmitting || pin.length !== 6}
              >
                <ShieldCheck className="size-4" />
                {isSubmitting ? "Đang xử lý..." : "Xác nhận PIN"}
              </Button>

              <div className="relative flex items-center py-0.5">
                <div className="flex-1 border-t border-white/10" />
                <span className="px-3 text-[11px] uppercase tracking-wider text-slate-500">
                  hoặc
                </span>
                <div className="flex-1 border-t border-white/10" />
              </div>

              <Button
                type="button"
                variant="outline"
                className="w-full border-pink-400/35 bg-[#D82D8B]/12 text-pink-200 hover:bg-[#D82D8B]/22 hover:text-white"
                disabled={isSubmitting}
                onClick={handleBiometricScan}
              >
                <Fingerprint className="size-4" />
                <ScanFace className="size-4" />
                Quét vân tay / FaceID
              </Button>
            </motion.form>
          )}
        </AnimatePresence>
      </DialogContent>
    </Dialog>
  );
}
