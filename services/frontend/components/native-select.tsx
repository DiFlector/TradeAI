import type { ComponentProps } from "react"

import { cn } from "@/lib/utils"

export function NativeSelect({ className, children, ...props }: ComponentProps<"select">) {
  return (
    <span className="relative inline-flex max-w-full">
      <select
        {...props}
        className={cn("max-w-full appearance-none border border-border bg-background py-1.5 pl-2.5 pr-8 text-xs text-foreground", className)}
      >
        {children}
      </select>
      <svg aria-hidden="true" viewBox="0 0 10 6" className="pointer-events-none absolute right-[10.25px] top-1/2 h-1.5 w-2.5 -translate-y-1/2" fill="none">
        <path d="M0.75 0.75 5 5l4.25-4.25" stroke="currentColor" strokeWidth="1.5" />
      </svg>
    </span>
  )
}
