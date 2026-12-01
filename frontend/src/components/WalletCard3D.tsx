"use client";

import * as React from "react";
import {
  motion,
  useMotionTemplate,
  useMotionValue,
  useSpring,
  useTransform,
} from "framer-motion";
import { Eye, EyeOff, ShieldCheck, Sparkles, Wifi } from "lucide-react";
import { formatVnd } from "@/components/PaymentConfirmCard";
import { cn } from "@/lib/utils";
import {
  WALLET_SOURCES,
  type ShieldAuraState,
  type WalletSourceId,
} from "@/types/chat";

export interface WalletCard3DProps {
  balance: number | null;
  activeWallet: WalletSourceId;
  onWalletChange: (id: WalletSourceId) => void;
  auraState?: ShieldAuraState;
  isLoading?: boolean;
  reducedEffects?: boolean;
  className?: string;
}

export const WalletCard3D = React.memo(function WalletCard3D({
  balance,
  activeWallet,
  onWalletChange,
  auraState = "idle",
  isLoading = false,
  reducedEffects = false,
  className,
}: WalletCard3DProps) {
  const [hideBalance, setHideBalance] = React.useState(false);
  const cardRef = React.useRef<HTMLDivElement>(null);

  const mouseX = useMotionValue(0.5);
  const mouseY = useMotionValue(0.5);

  const smoothX = useSpring(mouseX, { stiffness: 260, damping: 24 });
  const smoothY = useSpring(mouseY, { stiffness: 260, damping: 24 });

  const rotateY = useTransform(smoothX, [0, 1], [-12, 12]);
  const rotateX = useTransform(smoothY, [0, 1], [12, -12]);
  const sheenX = useTransform(smoothX, [0, 1], [0, 100]);
  const sheenY = useTransform(smoothY, [0, 1], [0, 100]);

  const sheenGradient = useMotionTemplate`radial-gradient(circle at ${sheenX}% ${sheenY}%, rgba(255,255,255,0.38) 0%, rgba(186,230,253,0.14) 28%, transparent 65%)`;

  const currentWallet =
    WALLET_SOURCES.find((w) => w.id === activeWallet) ?? WALLET_SOURCES[0];

  const handleMouseMove = (event: React.MouseEvent<HTMLDivElement>) => {
    if (reducedEffects) return;
    const el = cardRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width <= 0 || rect.height <= 0) return;
    mouseX.set((event.clientX - rect.left) / rect.width);
    mouseY.set((event.clientY - rect.top) / rect.height);
  };

  const handleMouseLeave = () => {
    if (reducedEffects) return;
    mouseX.set(0.5);
    mouseY.set(0.5);
  };

  const auraBadgeColor =
    auraState === "alert"
      ? "text-amber-200 border-amber-300/40 bg-amber-500/20"
      : auraState === "verified"
        ? "text-emerald-200 border-emerald-300/40 bg-emerald-500/20"
        : auraState === "scanning"
          ? "text-fuchsia-200 border-fuchsia-300/40 bg-fuchsia-500/20"
          : "text-pink-100 border-pink-200/35 bg-[#D82D8B]/25";

  return (
    <div className={cn("space-y-3", className)}>
      <div className="[perspective:1100px]">
        <motion.div
          ref={cardRef}
          onMouseMove={reducedEffects ? undefined : handleMouseMove}
          onMouseLeave={reducedEffects ? undefined : handleMouseLeave}
          style={{
            ...(reducedEffects
              ? {}
              : {
                  rotateX,
                  rotateY,
                  transformStyle: "preserve-3d",
                }),
            background: `linear-gradient(135deg, ${currentWallet.accentFrom}cc 0%, ${currentWallet.accentTo}b8 55%, rgba(15, 23, 42, 0.94) 100%)`,
            boxShadow: `inset 0 2px 6px rgba(255,255,255,0.45), inset 0 -10px 22px rgba(0,0,0,0.45), 0 22px 44px -10px ${currentWallet.glowColor}`,
          }}
          whileTap={{ scale: 0.985 }}
          transition={{ type: "spring", stiffness: 420, damping: 22 }}
          className="relative overflow-hidden rounded-[26px] border border-white/25 p-5 text-white select-none"
        >
          {/* Holographic specular sheen */}
          {!reducedEffects && (
            <motion.div
              aria-hidden="true"
              className="pointer-events-none absolute inset-0"
              style={{ background: sheenGradient }}
            />
          )}
          <div
            aria-hidden="true"
            className="pointer-events-none absolute inset-0 shield-hex-grid opacity-55"
          />

          <div
            className="relative z-10 flex flex-col justify-between gap-5"
            style={{ transform: "translateZ(24px)" }}
          >
            <div className="flex items-start justify-between gap-2">
              <div>
                <div className="flex items-center gap-1.5 text-[11px] font-semibold uppercase tracking-wider text-white/80">
                  <Sparkles className="size-3.5 text-pink-200" />
                  {currentWallet.name}
                </div>
                <p className="mt-0.5 text-[11px] text-white/70">
                  {currentWallet.networkLabel}
                </p>
              </div>
              <span
                className={cn(
                  "inline-flex items-center gap-1 rounded-full border px-2.5 py-0.5 text-[10px] font-semibold backdrop-blur-md",
                  auraBadgeColor
                )}
              >
                <ShieldCheck className="size-3" />
                Lá chắn AI
              </span>
            </div>

            <div>
              <div className="flex items-center justify-between gap-2">
                <span className="text-[11px] font-medium text-white/75">
                  Số dư khả dụng
                </span>
                <button
                  type="button"
                  onClick={() => setHideBalance((prev) => !prev)}
                  aria-label={hideBalance ? "Hiện số dư" : "Ẩn số dư"}
                  className="inline-flex items-center gap-1 rounded-full border border-white/25 bg-black/20 px-2.5 py-1 text-[11px] font-medium text-white/90 transition hover:bg-black/35 cursor-pointer"
                >
                  {hideBalance ? (
                    <>
                      <Eye className="size-3.5" /> Hiện
                    </>
                  ) : (
                    <>
                      <EyeOff className="size-3.5" /> Ẩn
                    </>
                  )}
                </button>
              </div>
              <div className="mt-1 font-mono text-2xl font-extrabold tracking-tight text-white drop-shadow-sm">
                {isLoading
                  ? "Đang tải..."
                  : hideBalance
                    ? "•••.•••.••• VNĐ"
                    : balance == null
                      ? "—"
                      : formatVnd(balance)}
              </div>
            </div>

            <div className="flex items-center justify-between border-t border-white/20 pt-3 text-xs">
              <div className="flex items-center gap-2 font-mono text-white/90">
                <span className="inline-block h-5 w-7 rounded-md border border-amber-200/50 bg-gradient-to-br from-amber-200/80 to-amber-500/50 shadow-inner" />
                <span>{currentWallet.accountMask}</span>
              </div>
              <div className="flex items-center gap-1.5 text-[11px] font-medium text-white/80">
                <Wifi className="size-3.5 rotate-90" />
                <span>{currentWallet.statusText}</span>
              </div>
            </div>
          </div>
        </motion.div>
      </div>

      {/* Minimalist segmented wallet switcher */}
      <div
        className="grid grid-cols-4 gap-1 rounded-full bg-white/[0.04] p-1"
        role="tablist"
        aria-label="Chọn nguồn ví"
      >
        {WALLET_SOURCES.map((wallet) => {
          const isActive = wallet.id === activeWallet;
          return (
            <motion.button
              key={wallet.id}
              type="button"
              role="tab"
              aria-selected={isActive}
              whileTap={{ scale: 0.96 }}
              transition={{ type: "spring", stiffness: 420, damping: 18 }}
              onClick={() => onWalletChange(wallet.id)}
              className={cn(
                "relative rounded-full px-2 py-1.5 text-[11px] font-semibold transition-all cursor-pointer truncate",
                isActive
                  ? "text-white"
                  : "text-slate-400 hover:bg-white/[0.07] hover:text-white"
              )}
            >
              {isActive && (
                <motion.span
                  layoutId="active-wallet-pill"
                  transition={{ type: "spring", stiffness: 420, damping: 24 }}
                  className="bubble-pill-primary absolute inset-0"
                />
              )}
              <span className="relative z-10">{wallet.shortLabel}</span>
            </motion.button>
          );
        })}
      </div>
    </div>
  );
});
