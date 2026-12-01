"use client";

import * as React from "react";
import { cn } from "@/lib/utils";

export interface SafePayLogoProps {
  size?: number;
  className?: string;
}

/**
 * SafePayLogo — Biểu tượng Bong bóng 3D khúc xạ ánh sáng bọc Khiên bảo mật.
 */
export function SafePayLogo({ size = 38, className }: SafePayLogoProps) {
  const uid = React.useId().replace(/:/g, "");
  const orbGradId = `sp-orb-${uid}`;
  const rimGradId = `sp-rim-${uid}`;
  const glossGradId = `sp-gloss-${uid}`;
  const shieldGradId = `sp-shield-${uid}`;
  const glowId = `sp-glow-${uid}`;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 48 48"
      fill="none"
      xmlns="http://www.w3.org/2000/svg"
      aria-label="SafePay Agent Logo"
      className={cn("shrink-0 select-none drop-shadow-[0_4px_12px_rgba(216,45,139,0.42)]", className)}
    >
      <defs>
        <radialGradient id={orbGradId} cx="34%" cy="28%" r="72%">
          <stop offset="0%" stopColor="#FF9ED2" stopOpacity="0.95" />
          <stop offset="32%" stopColor="#D82D8B" stopOpacity="0.88" />
          <stop offset="72%" stopColor="#A50064" stopOpacity="0.92" />
          <stop offset="100%" stopColor="#3B0426" stopOpacity="0.98" />
        </radialGradient>

        <linearGradient id={rimGradId} x1="8" y1="6" x2="40" y2="42" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FCE7F3" stopOpacity="0.92" />
          <stop offset="50%" stopColor="#F472B6" stopOpacity="0.45" />
          <stop offset="100%" stopColor="#A50064" stopOpacity="0.7" />
        </linearGradient>

        <linearGradient id={glossGradId} x1="12" y1="8" x2="26" y2="24" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.78" />
          <stop offset="100%" stopColor="#FFFFFF" stopOpacity="0" />
        </linearGradient>

        <linearGradient id={shieldGradId} x1="16" y1="13" x2="32" y2="35" gradientUnits="userSpaceOnUse">
          <stop offset="0%" stopColor="#FFFFFF" stopOpacity="0.98" />
          <stop offset="55%" stopColor="#FCE7F3" stopOpacity="0.88" />
          <stop offset="100%" stopColor="#F9A8D4" stopOpacity="0.82" />
        </linearGradient>

        <filter id={glowId} x="-20%" y="-20%" width="140%" height="140%">
          <feDropShadow dx="0" dy="2" stdDeviation="2" floodColor="#2A021B" floodOpacity="0.45" />
        </filter>
      </defs>

      {/* Main 3D Soap-Bubble Sphere */}
      <circle
        cx="24"
        cy="24"
        r="19.5"
        fill={`url(#${orbGradId})`}
        stroke={`url(#${rimGradId})`}
        strokeWidth="1.5"
      />

      {/* Bottom-right soft caustic bounce */}
      <path
        d="M17 38.5C23.5 41.5 33 38.5 37.5 31"
        stroke="#F9A8D4"
        strokeOpacity="0.42"
        strokeWidth="1.8"
        strokeLinecap="round"
      />

      {/* 3D Armored Shield inside the bubble */}
      <g filter={`url(#${glowId})`}>
        <path
          d="M24 12.2L33.4 15.8V23.2C33.4 29.1 29.4 33.8 24 35.8C18.6 33.8 14.6 29.1 14.6 23.2V15.8L24 12.2Z"
          fill={`url(#${shieldGradId})`}
          fillOpacity="0.24"
          stroke="#FFFFFF"
          strokeOpacity="0.92"
          strokeWidth="1.75"
          strokeLinejoin="round"
        />
        {/* Left-half facet bevel for 3D depth */}
        <path
          d="M24 12.6L15.1 16V23.1C15.1 28.7 18.8 33.1 24 35.1V12.6Z"
          fill="#FFFFFF"
          fillOpacity="0.16"
        />
        {/* Crisp verification checkmark */}
        <path
          d="M19.8 24.1L22.7 27L28.5 20.8"
          stroke="#FFFFFF"
          strokeWidth="2.3"
          strokeLinecap="round"
          strokeLinejoin="round"
        />
      </g>

      {/* Top-left bubble crescent specular highlight */}
      <path
        d="M11.8 19.5C12.2 13.5 16.9 8.9 22.8 8.3"
        stroke={`url(#${glossGradId})`}
        strokeWidth="2.8"
        strokeLinecap="round"
      />
      <circle cx="14.5" cy="13.2" r="1.4" fill="#FFFFFF" fillOpacity="0.88" />

      {/* Satellite micro bubbles */}
      <circle
        cx="41.5"
        cy="11.5"
        r="3.1"
        fill="#F472B6"
        fillOpacity="0.32"
        stroke="#FCE7F3"
        strokeOpacity="0.75"
        strokeWidth="1"
      />
      <circle cx="40.6" cy="10.6" r="0.8" fill="#FFFFFF" fillOpacity="0.9" />

      <circle
        cx="8.2"
        cy="36.5"
        r="2"
        fill="#D82D8B"
        fillOpacity="0.38"
        stroke="#F9A8D4"
        strokeOpacity="0.65"
        strokeWidth="0.9"
      />
    </svg>
  );
}
