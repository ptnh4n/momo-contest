"use client";

import * as React from "react";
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

export interface AgentShieldViewportProps extends AgentShieldCanvasProps {
  reducedEffects?: boolean;
}

export const AgentShieldViewport = React.memo(function AgentShieldViewport({
  reducedEffects = false,
  ...props
}: AgentShieldViewportProps) {
  if (reducedEffects || props.variant === "compact") {
    return (
      <ShieldOrbFallback
        state={props.state}
        boost={props.boost}
        variant={props.variant}
        className={props.className}
      />
    );
  }
  return <DynamicAgentShieldCanvas {...props} />;
});
