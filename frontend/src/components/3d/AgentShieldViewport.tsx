"use client";

import dynamic from "next/dynamic";
import { ShieldOrbFallback } from "@/components/3d/ShieldOrbFallback";
import type { AgentShieldCanvasProps } from "@/components/3d/AgentShieldCanvas";

const DynamicAgentShieldCanvas = dynamic(
  () => import("@/components/3d/AgentShieldCanvas"),
  {
    ssr: false,
    loading: () => <ShieldOrbFallback variant="hero" />,
  }
);

export function AgentShieldViewport(props: AgentShieldCanvasProps) {
  return <DynamicAgentShieldCanvas {...props} />;
}
