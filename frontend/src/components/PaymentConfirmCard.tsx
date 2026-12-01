"use client";

import * as React from "react";
import { animate, motion, useMotionValue, useTransform } from "framer-motion";
import {
  CheckCircle2,
  ChevronsRight,
  Clock,
  LockKeyhole,
  ScanLine,
  ShieldAlert,
  ShieldCheck,
  Wallet,
  XCircle,
} from "lucide-react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { DraftDbStatus, DraftObject, SourceType } from "@/services/demoService";
import { WALLET_SOURCES, type WalletSourceId } from "@/types/chat";

export interface PaymentConfirmCardProps {
  draft: DraftObject;
  walletSource?: WalletSourceId;
  riskScore?: number;
  xaiReasons?: string[];
  gatekeeperLatencyMs?: number | null;
  onConfirmClick: (draft: DraftObject) => void;
  onCancelClick?: (draft: DraftObject) => void;
  onConfirmHoverChange?: (hovered: boolean) => void;
  isCancelling?: boolean;
  actionsDisabled?: boolean;
}

export function formatVnd(amount: number): string {
  return `${new Intl.NumberFormat("vi-VN").format(amount)} VNĐ`;
}

function getStatusMeta(status: DraftDbStatus): {
  label: string;
  variant: "pending" | "completed" | "cancelled" | "blocked";
  Icon: React.ComponentType<{ className?: string }>;
} {
  switch (status) {
    case "COMPLETED":
      return { label: "ĐÃ THANH TOÁN", variant: "completed", Icon: CheckCircle2 };
    case "CANCELLED":
      return { label: "ĐÃ HỦY", variant: "cancelled", Icon: XCircle };
    case "BLOCKED":
      return { label: "ĐÃ CHẶN", variant: "blocked", Icon: ShieldAlert };
    case "DRAFT":
    case "PENDING":
    default:
      return { label: "CHỜ XÁC NHẬN", variant: "pending", Icon: Clock };
  }
}

function getSourceLabel(sourceType: SourceType): string {
  switch (sourceType) {
    case "OCR_RECEIPT":
      return "Ảnh hóa đơn OCR · Bắt buộc HITL";
    case "CHAT_RAW_ACCT":
      return "Số tài khoản trực tiếp";
    case "CHAT_CONTACT":
    default:
      return "Danh bạ đã lưu";
  }
}

/**
 * PaymentConfirmCard — Thẻ kính đơn lớp tối giản (Bubblephism + Shield).
 * Render trực tiếp dữ liệu thô từ object Draft DB (recipient_name, recipient_account,
 * bank_code, amount, status), không lồng card trong card.
 */
export const PaymentConfirmCard = React.memo(function PaymentConfirmCard({
  draft,
  walletSource = "momo",
  riskScore = 0.02,
  xaiReasons = [],
  gatekeeperLatencyMs = null,
  onConfirmClick,
  onCancelClick,
  onConfirmHoverChange,
  isCancelling = false,
  actionsDisabled = false,
}: PaymentConfirmCardProps) {
  const { label, variant, Icon } = getStatusMeta(draft.status);
  const isPending = draft.status === "DRAFT" || draft.status === "PENDING";
  const isBlocked = draft.status === "BLOCKED";
  const isCompleted = draft.status === "COMPLETED";

  const walletMeta =
    WALLET_SOURCES.find((w) => w.id === walletSource) ?? WALLET_SOURCES[0];

  const safetyPct =
    riskScore <= 0.02
      ? "99.8"
      : Math.max(1, (1 - Math.min(0.99, riskScore)) * 100).toFixed(1);

  const trackRef = React.useRef<HTMLDivElement>(null);
  const [maxSlide, setMaxSlide] = React.useState(260);
  const dragX = useMotionValue(0);

  React.useEffect(() => {
    const el = trackRef.current;
    if (!el) return;
    const updateWidth = () => {
      // Track padding p-1 (4px * 2 = 8px) + thumb size-8 (32px) = 40px
      const available = el.clientWidth - 40;
      setMaxSlide(Math.max(120, available));
    };
    updateWidth();
    const observer = new ResizeObserver(updateWidth);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  const slideFillWidth = useTransform(dragX, [0, maxSlide], ["0%", "100%"]);
  const slideTextOpacity = useTransform(dragX, [0, maxSlide * 0.6], [1, 0.12]);

  const handleDragEnd = () => {
    const current = dragX.get();
    if (current >= maxSlide * 0.72 && !actionsDisabled && !isCancelling) {
      animate(dragX, 0, { type: "spring", stiffness: 420, damping: 28 });
      onConfirmHoverChange?.(false);
      onConfirmClick(draft);
    } else {
      animate(dragX, 0, { type: "spring", stiffness: 420, damping: 28 });
    }
  };

  const auraClass = isBlocked
    ? "aura-alert"
    : isCompleted
      ? "aura-verified"
      : "aura-idle";

  const showDetailedReasons =
    xaiReasons.length > 0 &&
    (isBlocked ||
      draft.source_type === "OCR_RECEIPT" ||
      xaiReasons.some((r) => r.startsWith("GATEKEEPER_")));

  return (
    <motion.div
      initial={{ opacity: 0, y: 12, scale: 0.98 }}
      animate={{ opacity: 1, y: 0, scale: 1 }}
      transition={{ type: "spring", stiffness: 360, damping: 24 }}
      className="w-full max-w-[440px]"
    >
      <div
        className={cn(
          "shield-card shield-hex-grid overflow-hidden transition-all duration-300",
          auraClass
        )}
      >
        {isCompleted && (
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 overflow-hidden"
          >
            <div className="shimmer-sweep absolute inset-y-0 w-1/3 bg-gradient-to-r from-transparent via-emerald-300/12 to-transparent" />
          </div>
        )}

        {/* Top Bar */}
        <div className="flex items-center justify-between gap-2 border-b border-white/[0.06] px-4 py-3">
          <div className="flex items-center gap-2 min-w-0">
            {isBlocked ? (
              <ShieldAlert className="size-4 shrink-0 text-amber-300" />
            ) : (
              <ShieldCheck
                className={cn(
                  "size-4 shrink-0",
                  isCompleted ? "text-emerald-300" : "text-pink-300"
                )}
              />
            )}
            <span className="truncate text-xs font-bold uppercase tracking-wider text-slate-100">
              Lệnh chuyển tiền
            </span>
          </div>

          <Badge variant={variant} className="shrink-0">
            <Icon className="size-3" />
            {label}
          </Badge>
        </div>

        {/* Body (Zero nested boxes) */}
        <div className="space-y-4 p-4">
          {/* Amount & AI Verification inline */}
          <div className="flex flex-wrap items-end justify-between gap-2">
            <div>
              <span className="text-[11px] text-slate-400">Số tiền</span>
              <div
                className={cn(
                  "font-mono text-2xl font-extrabold tracking-tight",
                  isBlocked
                    ? "text-amber-300"
                    : isCompleted
                      ? "text-emerald-300"
                      : "text-white"
                )}
              >
                {formatVnd(draft.amount)}
              </div>
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {gatekeeperLatencyMs != null && (
                <span className="inline-flex items-center rounded-full bg-white/[0.06] px-2 py-1 font-mono text-[10px] font-medium text-pink-200">
                  ONNX · {gatekeeperLatencyMs.toFixed(1)}ms
                </span>
              )}
              <span
                className={cn(
                  "inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold",
                  isBlocked
                    ? "bg-amber-500/15 text-amber-200"
                    : "bg-emerald-500/15 text-emerald-200"
                )}
              >
                {isBlocked ? (
                  <>
                    <ShieldAlert className="size-3.5" />
                    Rủi ro {Math.round(riskScore * 100)}%
                  </>
                ) : (
                  <>
                    <ShieldCheck className="size-3.5" />
                    An toàn {safetyPct}%
                  </>
                )}
              </span>
            </div>
          </div>

          {/* Clean Hairline Rows */}
          <div className="divide-y divide-white/[0.06] border-t border-white/[0.06] text-xs">
            <div className="flex items-center justify-between gap-3 py-2">
              <span className="text-slate-400 shrink-0">Người nhận</span>
              <span className="font-semibold text-white text-right truncate">
                {draft.recipient_name}
              </span>
            </div>

            <div className="flex items-center justify-between gap-3 py-2">
              <span className="text-slate-400 shrink-0">Tài khoản</span>
              <span className="font-mono font-semibold text-pink-200 text-right">
                {draft.recipient_account}
                {draft.bank_code ? ` · ${draft.bank_code}` : ""}
              </span>
            </div>

            <div className="flex items-center justify-between gap-3 py-2">
              <span className="text-slate-400 shrink-0">Nguồn ví</span>
              <span className="inline-flex items-center gap-1.5 font-medium text-slate-200">
                <Wallet className="size-3.5 text-pink-300" />
                {walletMeta.name} ({walletMeta.accountMask})
              </span>
            </div>

            <div className="flex items-center justify-between gap-3 py-2">
              <span className="text-slate-400 shrink-0">Xác thực</span>
              <span className="inline-flex items-center gap-1 text-[11px] text-slate-300">
                <ScanLine className="size-3 text-pink-300" />
                {getSourceLabel(draft.source_type)}
              </span>
            </div>
          </div>

          {/* Borderless left-accent callout only when needed */}
          {showDetailedReasons && (
            <ul
              className={cn(
                "space-y-1 border-l-2 pl-3 text-[11px] leading-relaxed",
                isBlocked
                  ? "border-amber-400/70 text-amber-100"
                  : "border-pink-400/50 text-slate-300"
              )}
            >
              {xaiReasons.map((reason, idx) => (
                <li key={idx}>{reason}</li>
              ))}
            </ul>
          )}

          {isCompleted && (
            <motion.div
              initial={{ opacity: 0 }}
              animate={{ opacity: 1 }}
              className="flex items-center justify-between gap-2 border-t border-emerald-400/20 pt-3 text-xs text-emerald-200"
            >
              <span className="flex items-center gap-2 font-semibold">
                <LockKeyhole className="size-4 text-emerald-300 shrink-0" />
                Đã khóa lá chắn &amp; chuyển tiền thành công
              </span>
              <span className="font-mono text-[10px] text-emerald-300/75">
                {draft.tx_id}
              </span>
            </motion.div>
          )}
        </div>

        {/* Interactive Actions */}
        {isPending && (
          <div className="space-y-2.5 border-t border-white/[0.06] px-4 py-3.5">
            <div
              ref={trackRef}
              onMouseEnter={() => onConfirmHoverChange?.(true)}
              onMouseLeave={() => onConfirmHoverChange?.(false)}
              className="group relative flex h-10 items-center overflow-hidden rounded-full bg-white/[0.05] p-1 transition-colors hover:bg-white/[0.08]"
            >
              <motion.div
                style={{ width: slideFillWidth }}
                className="pointer-events-none absolute inset-y-0 left-0 rounded-full bg-gradient-to-r from-[#A50064]/50 via-[#D82D8B]/45 to-emerald-500/45"
              />

              <motion.span
                style={{ opacity: slideTextOpacity }}
                className="pointer-events-none absolute inset-0 flex items-center justify-center pl-8 text-[11px] font-semibold tracking-wide text-slate-300 group-hover:text-white"
              >
                Trượt sang phải để xác nhận
              </motion.span>

              <motion.button
                type="button"
                drag="x"
                dragConstraints={{ left: 0, right: maxSlide }}
                dragElastic={0.08}
                dragMomentum={false}
                style={{ x: dragX }}
                onDragStart={() => onConfirmHoverChange?.(true)}
                onDragEnd={handleDragEnd}
                whileHover={{ scale: 1.08 }}
                whileTap={{ scale: 0.94 }}
                disabled={actionsDisabled || isCancelling}
                aria-label="Kéo để xác nhận thanh toán"
                className="bubble-pill-primary relative z-10 flex size-8 shrink-0 cursor-grab items-center justify-center text-white active:cursor-grabbing disabled:opacity-50"
              >
                <ChevronsRight className="size-4" />
              </motion.button>
            </div>

            <div className="flex items-center gap-2">
              {onCancelClick && (
                <Button
                  type="button"
                  variant="ghost"
                  size="sm"
                  className="h-9 px-4 text-xs text-slate-400 hover:text-white"
                  disabled={isCancelling || actionsDisabled}
                  onClick={() => onCancelClick(draft)}
                >
                  Hủy
                </Button>
              )}
              <div
                className="flex-1"
                onMouseEnter={() => onConfirmHoverChange?.(true)}
                onMouseLeave={() => onConfirmHoverChange?.(false)}
              >
                <Button
                  type="button"
                  size="sm"
                  className="h-9 w-full text-xs font-bold"
                  disabled={isCancelling || actionsDisabled}
                  onClick={() => {
                    onConfirmHoverChange?.(false);
                    onConfirmClick(draft);
                  }}
                >
                  <ShieldCheck className="size-4" />
                  Xác nhận thanh toán
                </Button>
              </div>
            </div>
          </div>
        )}
      </div>
    </motion.div>
  );
});
