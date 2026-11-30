import * as React from "react";
import { Slot } from "@radix-ui/react-slot";
import { cva, type VariantProps } from "class-variance-authority";
import { cn } from "@/lib/utils";

const buttonVariants = cva(
  "inline-flex items-center justify-center gap-2 whitespace-nowrap rounded-full text-sm font-semibold transition-all duration-150 disabled:pointer-events-none disabled:opacity-45 [&_svg]:pointer-events-none [&_svg:not([class*='size-'])]:size-4 shrink-0 cursor-pointer focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-[#D82D8B]/50 hover:-translate-y-0.5 active:translate-y-0 active:scale-[0.97]",
  {
    variants: {
      variant: {
        default:
          "btn-momo-shine text-white",
        destructive:
          "border border-amber-300/40 bg-gradient-to-br from-amber-500 to-orange-600 text-white shadow-[inset_0_2px_5px_rgba(255,255,255,0.35),0_8px_20px_rgba(245,158,11,0.25)] hover:brightness-110 hover:shadow-[0_12px_26px_rgba(245,158,11,0.4)]",
        outline:
          "border border-white/10 bg-white/[0.04] text-slate-200 hover:border-[#D82D8B]/50 hover:bg-[#D82D8B]/15 hover:text-white hover:shadow-[0_6px_18px_rgba(216,45,139,0.2)]",
        secondary:
          "border border-white/10 bg-white/[0.06] text-slate-100 hover:bg-white/[0.12]",
        ghost: "hover:bg-[#D82D8B]/14 text-slate-300 hover:text-white",
      },
      size: {
        default: "h-10 px-4 py-2",
        sm: "h-8 rounded-full px-3.5 text-xs",
        lg: "h-11 rounded-full px-6 text-sm",
        icon: "size-9 rounded-full",
      },
    },
    defaultVariants: {
      variant: "default",
      size: "default",
    },
  }
);

export interface ButtonProps
  extends React.ButtonHTMLAttributes<HTMLButtonElement>,
    VariantProps<typeof buttonVariants> {
  asChild?: boolean;
}

const Button = React.forwardRef<HTMLButtonElement, ButtonProps>(
  ({ className, variant, size, asChild = false, ...props }, ref) => {
    const Comp = asChild ? Slot : "button";
    return (
      <Comp
        className={cn(buttonVariants({ variant, size, className }))}
        ref={ref}
        {...props}
      />
    );
  }
);
Button.displayName = "Button";

export { Button, buttonVariants };
