"use client";

import * as React from "react";
import { ShieldAlert, ShieldCheck, Sparkles } from "lucide-react";
import { cn } from "@/lib/utils";
import type { ShieldAuraState } from "@/types/chat";

export interface ShieldOrbFallbackProps {
  state?: ShieldAuraState;
  boost?: boolean;
  variant?: "hero" | "compact";
  className?: string;
}

const STATE_PALETTE: Record<
  ShieldAuraState,
  {
    gradient: string;
    ring: string;
    glow: string;
    Icon: React.ComponentType<{ className?: string }>;
  }
> = {
  idle: {
    gradient:
      "radial-gradient(circle at 30% 28%, rgba(252,231,243,0.92) 0%, rgba(216,45,139,0.72) 40%, rgba(165,0,100,0.62) 76%, rgba(20,10,30,0.88) 100%)",
    ring: "border-pink-300/50",
    glow: "shadow-[0_0_32px_rgba(216,45,139,0.48)]",
    Icon: Sparkles,
  },
  scanning: {
    gradient:
      "radial-gradient(circle at 30% 28%, rgba(250,232,255,0.92) 0%, rgba(192,38,211,0.74) 42%, rgba(165,0,100,0.58) 78%, rgba(20,10,30,0.88) 100%)",
    ring: "border-fuchsia-300/55",
    glow: "shadow-[0_0_36px_rgba(192,38,211,0.5)]",
    Icon: Sparkles,
  },
  verified: {
    gradient:
      "radial-gradient(circle at 30% 28%, rgba(209,250,229,0.92) 0%, rgba(16,185,129,0.72) 42%, rgba(56,189,248,0.48) 78%, rgba(15,23,42,0.88) 100%)",
    ring: "border-emerald-300/60",
    glow: "shadow-[0_0_38px_rgba(16,185,129,0.55)]",
    Icon: ShieldCheck,
  },
  alert: {
    gradient:
      "radial-gradient(circle at 30% 28%, rgba(254,243,199,0.92) 0%, rgba(245,158,11,0.76) 44%, rgba(239,68,68,0.52) 78%, rgba(15,23,42,0.9) 100%)",
    ring: "border-amber-300/60",
    glow: "shadow-[0_0_38px_rgba(245,158,11,0.52)]",
    Icon: ShieldAlert,
  },
};

export function ShieldOrbFallback({
  state = "idle",
  boost = false,
  variant = "hero",
  className,
}: ShieldOrbFallbackProps) {
  const palette = STATE_PALETTE[state];
  const Icon = palette.Icon;
  const isCompact = variant === "compact";

  return (
    <div
      className={cn(
        "relative flex items-center justify-center select-none",
        isCompact ? "size-11" : "size-48",
        className
      )}
    >
      <div
        className={cn(
          "absolute inset-1 rounded-full border border-dashed",
          (boost || state === "scanning") && "animate-spin",
          palette.ring
        )}
        style={
          boost || state === "scanning"
            ? { animationDuration: "4s" }
            : undefined
        }
      />
      <div
        className={cn(
          "relative flex items-center justify-center rounded-full border border-white/40 transition-transform duration-300",
          palette.glow,
          isCompact ? "size-7" : "size-28",
          boost && "scale-105"
        )}
        style={{
          background: palette.gradient,
          boxShadow:
            "inset 0 4px 10px rgba(255,255,255,0.55), inset 0 -8px 16px rgba(0,0,0,0.4)",
        }}
      >
        <Icon
          className={cn(
            "text-white/95 drop-shadow",
            isCompact ? "size-3.5" : "size-9"
          )}
        />
      </div>
    </div>
  );
}
