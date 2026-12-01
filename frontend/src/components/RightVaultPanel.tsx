"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  Activity,
  ArrowUpRight,
  CheckCircle2,
  CreditCard,
  LockKeyhole,
  ShieldAlert,
  ShieldCheck,
} from "lucide-react";
import { WalletCard3D } from "@/components/WalletCard3D";
import { formatVnd } from "@/components/PaymentConfirmCard";
import { cn } from "@/lib/utils";
import type { TransactionView } from "@/services/demoService";
import type { ShieldAuraState, WalletSourceId } from "@/types/chat";

export interface RightVaultPanelProps {
  balance: number | null;
  dailyTransferred: number;
  autoApproveLimit: number;
  recentTransactions: TransactionView[];
  activeWallet: WalletSourceId;
  onWalletChange: (id: WalletSourceId) => void;
  auraState: ShieldAuraState;
  gatekeeperLoaded: boolean;
  lastGatekeeperLatencyMs?: number | null;
  isLoading: boolean;
  reducedEffects?: boolean;
  onViewAllTransactions: () => void;
}

const DAILY_SBV_LIMIT = 20_000_000;

export const RightVaultPanel = React.memo(function RightVaultPanel({
  balance,
  dailyTransferred,
  autoApproveLimit,
  recentTransactions,
  activeWallet,
  onWalletChange,
  auraState,
  gatekeeperLoaded,
  lastGatekeeperLatencyMs,
  isLoading,
  reducedEffects = false,
  onViewAllTransactions,
}: RightVaultPanelProps) {
  const securityScore =
    auraState === "alert" ? 84.5 : auraState === "scanning" ? 96.4 : 99.8;

  const limitRatio = Math.min(1, dailyTransferred / DAILY_SBV_LIMIT);
  const limitPercent = Math.round(limitRatio * 100);

  const ringStroke =
    auraState === "alert"
      ? "#F59E0B"
      : auraState === "scanning"
        ? "#C026D3"
        : auraState === "verified"
          ? "#10B981"
          : "#D82D8B";

  const statusText =
    auraState === "alert"
      ? "Phát hiện bất thường"
      : auraState === "scanning"
        ? "Đang quét"
        : auraState === "verified"
          ? "Đã khóa"
          : "An toàn";

  return (
    <aside className="rail-surface flex h-full w-full flex-col overflow-hidden p-4">
      <div className="shield-scroll min-h-0 flex-1 space-y-5 overflow-y-auto pr-0.5">
        {/* 3D Tilt E-Wallet Card (Primary Focal Card) */}
        <WalletCard3D
          balance={balance}
          activeWallet={activeWallet}
          onWalletChange={onWalletChange}
          auraState={auraState}
          isLoading={isLoading}
          reducedEffects={reducedEffects}
        />

        {/* Flat AI Shield Telemetry Section (no outer card frame) */}
        <section
          aria-label="Giám sát Lá chắn AI"
          className="border-t border-white/[0.07] pt-4"
        >
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <Activity className="size-4 text-pink-300" />
              <h2 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Giám sát Lá chắn
              </h2>
            </div>
            <span
              className={cn(
                "text-[11px] font-semibold",
                auraState === "alert"
                  ? "text-amber-300"
                  : auraState === "verified"
                    ? "text-emerald-300"
                    : "text-pink-200"
              )}
            >
              {statusText}
            </span>
          </div>

          <div className="mt-3.5 flex items-center gap-3.5">
            <div className="relative flex size-[74px] shrink-0 items-center justify-center">
              <svg className="size-[74px] -rotate-90" viewBox="0 0 80 80">
                <circle
                  cx="40"
                  cy="40"
                  r="33"
                  fill="none"
                  stroke="rgba(255,255,255,0.08)"
                  strokeWidth="6"
                />
                <motion.circle
                  cx="40"
                  cy="40"
                  r="33"
                  fill="none"
                  stroke={ringStroke}
                  strokeWidth="6"
                  strokeLinecap="round"
                  strokeDasharray={2 * Math.PI * 33}
                  initial={{ strokeDashoffset: 2 * Math.PI * 33 }}
                  animate={{
                    strokeDashoffset:
                      2 * Math.PI * 33 * (1 - securityScore / 100),
                  }}
                  transition={{ duration: 0.9, ease: "easeOut" }}
                />
              </svg>
              <div className="absolute inset-0 flex flex-col items-center justify-center text-center">
                <span className="font-mono text-sm font-extrabold text-white">
                  {securityScore}%
                </span>
                <span className="text-[9px] text-slate-400">An toàn</span>
              </div>
            </div>

            <div className="min-w-0 flex-1 space-y-1.5 text-[11px]">
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">Privacy Proxy</span>
                <span className="inline-flex items-center gap-1 font-semibold text-emerald-300">
                  <LockKeyhole className="size-3" /> 0% PII
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">Gatekeeper AI</span>
                <span className="inline-flex items-center gap-1 font-semibold text-pink-200">
                  <ShieldCheck className="size-3" />
                  {gatekeeperLoaded
                    ? lastGatekeeperLatencyMs != null
                      ? `ONNX Active · ${lastGatekeeperLatencyMs.toFixed(1)}ms`
                      : "ONNX Active"
                    : "Sẵn sàng"}
                </span>
              </div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-slate-400">Chống lừa đảo</span>
                <span className="inline-flex items-center gap-1 font-semibold text-emerald-300">
                  {auraState === "alert" ? (
                    <>
                      <ShieldAlert className="size-3 text-amber-300" />
                      <span className="text-amber-300">Đang chặn</span>
                    </>
                  ) : (
                    <>
                      <CheckCircle2 className="size-3" /> 24/7
                    </>
                  )}
                </span>
              </div>
            </div>
          </div>

          {/* Spending Limit Progress Bar */}
          <div className="mt-4 space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-400">Hạn mức ngày (NHNN)</span>
              <span className="font-mono font-semibold text-slate-200">
                {formatVnd(dailyTransferred)} / 20tr
              </span>
            </div>

            <div className="h-2 w-full overflow-hidden rounded-full bg-white/[0.08]">
              <motion.div
                initial={{ width: 0 }}
                animate={{ width: `${Math.max(4, limitPercent)}%` }}
                transition={{ duration: 0.6, ease: "easeOut" }}
                className="h-full rounded-full bg-gradient-to-r from-[#A50064] via-[#D82D8B] to-pink-400"
              />
            </div>

            <div className="flex items-center justify-between text-[10px] text-slate-500">
              <span>Tự duyệt tin cậy: ≤ {formatVnd(autoApproveLimit)}</span>
              <span className="font-mono">{limitPercent}%</span>
            </div>
          </div>
        </section>

        {/* Flat Recent Transactions List (no nested card borders) */}
        <section
          aria-label="Giao dịch gần đây"
          className="border-t border-white/[0.07] pt-4"
        >
          <div className="mb-2 flex items-center justify-between">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-200">
              Giao dịch gần đây
            </h2>
            <button
              type="button"
              onClick={onViewAllTransactions}
              className="rounded-full px-2 py-0.5 text-[11px] font-semibold text-pink-300 transition hover:bg-[#D82D8B]/15 hover:text-pink-100 cursor-pointer"
            >
              Xem tất cả
            </button>
          </div>

          {recentTransactions.length === 0 ? (
            <p className="py-4 text-center text-xs text-slate-500">
              Chưa có giao dịch hoàn tất nào.
            </p>
          ) : (
            <div className="space-y-0.5">
              {recentTransactions.slice(0, 5).map((tx) => (
                <button
                  key={tx.tx_id}
                  type="button"
                  onClick={onViewAllTransactions}
                  className="interactive-row group flex w-full items-center justify-between gap-2.5 px-2 py-2 text-left cursor-pointer"
                >
                  <div className="flex items-center gap-2.5 min-w-0">
                    <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-white/[0.05] text-pink-200 transition-colors group-hover:bg-[#D82D8B]/25 group-hover:text-white">
                      {tx.note?.toLowerCase().includes("điện") ? (
                        <CreditCard className="size-3.5" />
                      ) : (
                        <ArrowUpRight className="size-3.5 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                      )}
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-xs font-semibold text-slate-100 group-hover:text-white">
                        {tx.recipient_name}
                      </p>
                      <p className="truncate text-[10px] text-slate-400">
                        {tx.bank_code} · {tx.completed_at}
                      </p>
                    </div>
                  </div>

                  <div className="text-right shrink-0">
                    <p className="font-mono text-xs font-bold text-emerald-300">
                      -{formatVnd(tx.amount)}
                    </p>
                    <p className="text-[10px] text-emerald-400/80">An toàn</p>
                  </div>
                </button>
              ))}
            </div>
          )}
        </section>
      </div>
    </aside>
  );
});
