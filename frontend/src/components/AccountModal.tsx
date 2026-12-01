"use client";

import * as React from "react";
import {
  CheckCircle2,
  Cpu,
  KeyRound,
  RotateCcw,
  ShieldCheck,
  Sparkles,
  UserCheck,
  Wifi,
  WifiOff,
} from "lucide-react";
import {
  Dialog,
  DialogContent,
  DialogDescription,
  DialogHeader,
  DialogTitle,
} from "@/components/ui/dialog";
import { Button } from "@/components/ui/button";
import { formatVnd } from "@/components/PaymentConfirmCard";
import { cn } from "@/lib/utils";

export interface AccountModalProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  balance: number | null;
  dailyTransferred: number;
  autoApproveLimit: number;
  isDemoOfflineMode: boolean;
  onToggleDemoOfflineMode: (enabled: boolean) => void;
  reducedEffects?: boolean;
  onToggleReducedEffects?: (enabled: boolean) => void;
  backendReachable: boolean | null;
  onResetDemo: () => Promise<void>;
  isResetting: boolean;
}

export function AccountModal({
  open,
  onOpenChange,
  balance,
  dailyTransferred,
  autoApproveLimit,
  isDemoOfflineMode,
  onToggleDemoOfflineMode,
  reducedEffects = true,
  onToggleReducedEffects,
  backendReachable,
  onResetDemo,
  isResetting,
}: AccountModalProps) {
  return (
    <Dialog open={open} onOpenChange={onOpenChange}>
      <DialogContent className="max-w-[440px]">
        <DialogHeader>
          <div className="bubble-pill-primary mx-auto mb-2 flex size-12 items-center justify-center text-base font-extrabold text-white">
            ND
          </div>
          <DialogTitle>Tài khoản &amp; Cấu hình Bảo mật</DialogTitle>
          <DialogDescription>
            Thông tin tài khoản thử nghiệm SafePay &amp; chế độ kết nối API
          </DialogDescription>
        </DialogHeader>

        <div className="space-y-4 text-xs">
          {/* Identity Summary (flat hairline) */}
          <div className="space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="flex items-center gap-1.5 font-bold text-white">
                <UserCheck className="size-4 text-emerald-300" />
                Người Dùng Demo
              </span>
              <span className="inline-flex items-center gap-1 rounded-full bg-emerald-500/15 px-2.5 py-0.5 text-[10px] font-semibold text-emerald-200">
                <CheckCircle2 className="size-3" /> eKYC Đã xác thực
              </span>
            </div>

            <div className="grid grid-cols-2 gap-3 text-[11px]">
              <div>
                <p className="text-slate-400">Mã định danh</p>
                <p className="mt-0.5 font-mono font-semibold text-pink-200">
                  u_demo
                </p>
              </div>
              <div>
                <p className="flex items-center gap-1 text-slate-400">
                  <KeyRound className="size-3 text-amber-300" /> Mã PIN Demo
                </p>
                <p className="mt-0.5 font-mono font-semibold text-amber-200">
                  123456
                </p>
              </div>
            </div>
          </div>

          {/* Limits */}
          <div className="divide-y divide-white/[0.06] border-t border-white/[0.08] pt-2">
            <div className="flex items-center justify-between py-2">
              <span className="text-slate-400">Số dư hiện tại</span>
              <span className="font-mono font-bold text-white">
                {balance == null ? "—" : formatVnd(balance)}
              </span>
            </div>
            <div className="flex items-center justify-between py-2">
              <span className="text-slate-400">Đã chuyển hôm nay</span>
              <span className="font-mono font-semibold text-slate-200">
                {formatVnd(dailyTransferred)}
              </span>
            </div>
            <div className="flex items-center justify-between py-2">
              <span className="text-slate-400">Hạn mức tự duyệt tin cậy</span>
              <span className="font-mono font-semibold text-pink-200">
                {formatVnd(autoApproveLimit)}
              </span>
            </div>
            <div className="flex items-center justify-between py-2">
              <span className="text-slate-400">Ngưỡng HITL (NHNN)</span>
              <span className="font-mono font-semibold text-emerald-300">
                ≥ 10.000.000 VNĐ/lần
              </span>
            </div>
          </div>

          {/* Connection Mode Switcher */}
          <div className="flex items-center justify-between gap-3 border-t border-white/[0.08] pt-3.5">
            <div className="flex items-center gap-2.5">
              {isDemoOfflineMode ? (
                <Cpu className="size-4 text-fuchsia-300" />
              ) : backendReachable ? (
                <Wifi className="size-4 text-emerald-300" />
              ) : (
                <WifiOff className="size-4 text-amber-300" />
              )}
              <div>
                <p className="font-semibold text-white">
                  Chế độ Mô phỏng Demo (Offline)
                </p>
                <p className="text-[10px] text-slate-400">
                  {isDemoOfflineMode
                    ? "Đang chạy Sandbox nội bộ trên trình duyệt"
                    : backendReachable
                      ? "Đang kết nối Live FastAPI Backend"
                      : "Live Backend hiện không phản hồi"}
                </p>
              </div>
            </div>

            <button
              type="button"
              role="switch"
              aria-checked={isDemoOfflineMode}
              onClick={() => onToggleDemoOfflineMode(!isDemoOfflineMode)}
              className={cn(
                "relative h-6 w-11 shrink-0 rounded-full border transition-colors cursor-pointer",
                isDemoOfflineMode
                  ? "border-pink-300/50 bg-[#D82D8B]"
                  : "border-white/20 bg-white/10 hover:bg-white/15"
              )}
            >
              <span
                className={cn(
                  "block size-4 rounded-full bg-white shadow transition-transform",
                  isDemoOfflineMode ? "translate-x-6" : "translate-x-1"
                )}
              />
            </button>
          </div>

          {onToggleReducedEffects && (
            <div className="flex items-center justify-between gap-3 border-t border-white/[0.08] pt-3.5">
              <div className="flex items-center gap-2.5">
                <Sparkles className="size-4 text-pink-300" />
                <div>
                  <p className="font-semibold text-white">
                    Chế độ Mượt (Tắt hiệu ứng 3D)
                  </p>
                  <p className="text-[10px] text-slate-400">
                    {reducedEffects
                      ? "Đang tắt 3D WebGL & hiệu ứng nặng để gõ mượt hơn"
                      : "Đang bật lõi 3D WebGL & thẻ nghiêng tương tác"}
                  </p>
                </div>
              </div>

              <button
                type="button"
                role="switch"
                aria-checked={reducedEffects}
                onClick={() => onToggleReducedEffects(!reducedEffects)}
                className={cn(
                  "relative h-6 w-11 shrink-0 rounded-full border transition-colors cursor-pointer",
                  reducedEffects
                    ? "border-pink-300/50 bg-[#D82D8B]"
                    : "border-white/20 bg-white/10 hover:bg-white/15"
                )}
              >
                <span
                  className={cn(
                    "block size-4 rounded-full bg-white shadow transition-transform",
                    reducedEffects ? "translate-x-6" : "translate-x-1"
                  )}
                />
              </button>
            </div>
          )}

          <div className="flex items-center gap-2 pt-1">
            <Button
              type="button"
              variant="outline"
              className="flex-1"
              disabled={isResetting}
              onClick={async () => {
                await onResetDemo();
                onOpenChange(false);
              }}
            >
              <RotateCcw
                className={cn("size-4", isResetting && "animate-spin")}
              />
              Reset tài khoản Demo
            </Button>
            <Button
              type="button"
              className="flex-1"
              onClick={() => onOpenChange(false)}
            >
              <ShieldCheck className="size-4" />
              Hoàn tất
            </Button>
          </div>
        </div>
      </DialogContent>
    </Dialog>
  );
}
