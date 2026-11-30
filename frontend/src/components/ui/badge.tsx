import * as React from "react";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const badgeVariants = cva(
  "inline-flex items-center gap-1 rounded-full px-2.5 py-0.5 text-[11px] font-semibold tracking-wide transition-colors",
  {
    variants: {
      variant: {
        pending: "bg-[#D82D8B]/18 text-pink-200",
        completed: "bg-emerald-500/18 text-emerald-200",
        cancelled: "bg-white/[0.07] text-slate-300",
        blocked: "bg-amber-500/18 text-amber-200",
        trusted: "bg-[#A50064]/28 text-pink-100",
        outline: "bg-white/[0.06] text-slate-300",
      },
    },
    defaultVariants: {
      variant: "outline",
    },
  }
);

export interface BadgeProps
  extends React.HTMLAttributes<HTMLDivElement>,
    VariantProps<typeof badgeVariants> {}

function Badge({ className, variant, ...props }: BadgeProps) {
  return <div className={cn(badgeVariants({ variant }), className)} {...props} />;
}

export { Badge, badgeVariants };
