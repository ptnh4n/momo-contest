"use client";

import * as React from "react";
import { motion } from "framer-motion";
import {
  ChevronRight,
  History,
  MessageSquare,
  Plus,
  Search,
  Shield,
  ShieldCheck,
  Trash2,
  UserCheck,
  Users,
  Wallet,
  X,
} from "lucide-react";
import { cn } from "@/lib/utils";
import type { ActiveTab, ChatSession, ShieldAuraState } from "@/types/chat";

export interface SidebarDockProps {
  activeTab: ActiveTab;
  onSelectTab: (tab: ActiveTab) => void;
  sessions: ChatSession[];
  activeSessionId: string;
  onSelectSession: (sessionId: string) => void;
  onNewChat: () => void;
  onDeleteSession: (sessionId: string) => void;
  onOpenAccount: () => void;
  contactsCount: number;
  transactionsCount: number;
  auraState: ShieldAuraState;
  isDemoOfflineMode: boolean;
  backendReachable: boolean | null;
  isMobileDrawer?: boolean;
  onCloseMobile?: () => void;
}

const NAV_ITEMS: {
  id: ActiveTab;
  label: string;
  Icon: React.ComponentType<{ className?: string }>;
}[] = [
  { id: "chat", label: "Trợ lý thanh toán", Icon: MessageSquare },
  { id: "contacts", label: "Danh bạ", Icon: Users },
  { id: "wallets", label: "Ví & Liên kết", Icon: Wallet },
  { id: "transactions", label: "Lịch sử giao dịch", Icon: History },
  { id: "security", label: "Lá chắn bảo mật", Icon: Shield },
];

function formatSessionTime(iso: string): string {
  if (!iso) return "Mới";
  try {
    const d = new Date(iso);
    return d.toLocaleTimeString("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "Hôm nay";
  }
}

function isSameDay(iso: string, refDateKey: string): boolean {
  if (!iso || !refDateKey) return true;
  return iso.slice(0, 10) === refDateKey;
}

const emptySubscribe = () => () => {};

export function SidebarDock({
  activeTab,
  onSelectTab,
  sessions,
  activeSessionId,
  onSelectSession,
  onNewChat,
  onDeleteSession,
  onOpenAccount,
  contactsCount,
  transactionsCount,
  auraState,
  isDemoOfflineMode,
  backendReachable,
  isMobileDrawer = false,
  onCloseMobile,
}: SidebarDockProps) {
  const [searchQuery, setSearchQuery] = React.useState("");
  const todayKey = React.useSyncExternalStore(
    emptySubscribe,
    () => new Date().toISOString().slice(0, 10),
    () => ""
  );

  const filteredSessions = React.useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    if (!q) return sessions;
    return sessions.filter((s) => s.title.toLowerCase().includes(q));
  }, [sessions, searchQuery]);

  const todaySessions = filteredSessions.filter((s) =>
    isSameDay(s.updatedAt, todayKey)
  );
  const olderSessions = filteredSessions.filter(
    (s) => !isSameDay(s.updatedAt, todayKey)
  );

  const auraDotClass =
    auraState === "alert"
      ? "bg-amber-400 shadow-[0_0_8px_#f59e0b]"
      : auraState === "scanning"
        ? "bg-fuchsia-400 shadow-[0_0_8px_#c026d3]"
        : "bg-emerald-400 shadow-[0_0_8px_#10b981]";

  const renderSessionRow = (session: ChatSession) => {
    const isActive = session.id === activeSessionId && activeTab === "chat";
    const dotColor =
      session.lastAura === "alert"
        ? "bg-amber-400"
        : session.lastAura === "verified"
          ? "bg-emerald-400"
          : session.lastAura === "scanning"
            ? "bg-fuchsia-400"
            : "bg-[#D82D8B]";

    return (
      <div
        key={session.id}
        className={cn(
          "interactive-row group relative flex items-center gap-2 px-2.5 py-2 text-xs",
          isActive
            ? "bg-[#D82D8B]/18 text-white"
            : "text-slate-300 hover:text-white"
        )}
      >
        <button
          type="button"
          onClick={() => {
            onSelectSession(session.id);
            onSelectTab("chat");
            onCloseMobile?.();
          }}
          className="flex min-w-0 flex-1 items-center gap-2.5 text-left cursor-pointer"
        >
          <span className={cn("size-1.5 shrink-0 rounded-full", dotColor)} />
          <div className="min-w-0 flex-1">
            <p className="truncate font-medium">{session.title}</p>
            <p className="text-[10px] text-slate-500">
              {session.items.length > 0
                ? `${session.items.length} mục · ${formatSessionTime(session.updatedAt)}`
                : "Chưa có tin nhắn"}
            </p>
          </div>
        </button>

        {sessions.length > 1 && (
          <button
            type="button"
            onClick={(e) => {
              e.stopPropagation();
              onDeleteSession(session.id);
            }}
            aria-label={`Xóa cuộc trò chuyện ${session.title}`}
            className="opacity-0 group-hover:opacity-100 focus:opacity-100 rounded-full p-1 text-slate-400 transition hover:bg-white/10 hover:text-amber-300 cursor-pointer"
          >
            <Trash2 className="size-3.5" />
          </button>
        )}
      </div>
    );
  };

  return (
    <aside
      className={cn(
        "rail-surface flex h-full w-full flex-col overflow-hidden px-3 py-4",
        isMobileDrawer && "border-r border-white/10"
      )}
    >
      {/* Brand Header */}
      <div className="flex items-center justify-between gap-2 px-1.5 pb-4">
        <div className="flex items-center gap-2.5 min-w-0">
          <div className="bubble-pill-primary flex size-9 shrink-0 items-center justify-center text-white">
            <ShieldCheck className="size-4.5" />
          </div>
          <div className="min-w-0">
            <div className="flex items-center gap-1.5">
              <span className="text-sm font-extrabold tracking-tight text-white truncate">
                SafePay Agent
              </span>
              <span className="rounded-full bg-[#D82D8B]/20 px-1.5 py-0.5 text-[9px] font-bold uppercase text-pink-200">
                MoMo
              </span>
            </div>
            <p className="text-[11px] text-slate-400 truncate">
              Trợ lý thanh toán ví MoMo
            </p>
          </div>
        </div>

        {isMobileDrawer && onCloseMobile && (
          <button
            type="button"
            onClick={onCloseMobile}
            aria-label="Đóng thanh bên"
            className="rounded-full p-1.5 text-slate-300 transition hover:bg-white/10 hover:text-white cursor-pointer"
          >
            <X className="size-4" />
          </button>
        )}
      </div>

      {/* New Chat Button with Shine */}
      <motion.button
        type="button"
        whileTap={{ scale: 0.97 }}
        transition={{ type: "spring", stiffness: 420, damping: 18 }}
        onClick={() => {
          onNewChat();
          onSelectTab("chat");
          onCloseMobile?.();
        }}
        className="btn-momo-shine mb-4 flex w-full items-center justify-center gap-2 py-2.5 text-xs font-bold text-white cursor-pointer"
      >
        <Plus className="size-4" />
        Đoạn chat mới
      </motion.button>

      {/* Navigation Links (flat, borderless at rest, bright hover) */}
      <nav aria-label="Điều hướng chính" className="space-y-0.5">
        {NAV_ITEMS.map(({ id, label, Icon }) => {
          const isActive = activeTab === id;
          const count =
            id === "contacts"
              ? contactsCount
              : id === "transactions"
                ? transactionsCount
                : null;

          return (
            <button
              key={id}
              type="button"
              onClick={() => {
                onSelectTab(id);
                onCloseMobile?.();
              }}
              className={cn(
                "interactive-row group relative flex w-full items-center justify-between gap-2 px-3 py-2 text-xs font-semibold cursor-pointer",
                isActive ? "text-white" : "text-slate-400 hover:text-white"
              )}
            >
              {isActive && (
                <motion.span
                  layoutId="nav-active-bubble"
                  transition={{ type: "spring", stiffness: 420, damping: 28 }}
                  className="absolute inset-0 rounded-[14px] bg-[#D82D8B]/18 shadow-[inset_0_1px_0_rgba(255,255,255,0.12)]"
                />
              )}
              <span className="relative z-10 flex items-center gap-2.5 min-w-0">
                <Icon
                  className={cn(
                    "size-4 shrink-0 transition-colors",
                    isActive
                      ? "text-pink-300"
                      : "text-slate-400 group-hover:text-pink-300"
                  )}
                />
                <span className="truncate">{label}</span>
              </span>

              {count !== null && (
                <span
                  className={cn(
                    "relative z-10 font-mono text-[11px]",
                    isActive
                      ? "text-pink-200"
                      : "text-slate-500 group-hover:text-pink-200"
                  )}
                >
                  {count}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Chat History Section */}
      <div className="mt-4 flex min-h-0 flex-1 flex-col border-t border-white/[0.07] pt-3.5">
        <div className="mb-2 flex items-center justify-between px-1.5">
          <span className="text-[11px] font-bold uppercase tracking-wider text-slate-400">
            Lịch sử chat
          </span>
          <span className="font-mono text-[10px] text-slate-500">
            {sessions.length}
          </span>
        </div>

        <div className="relative mb-2">
          <Search className="pointer-events-none absolute left-3 top-1/2 size-3.5 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Tìm cuộc trò chuyện..."
            className="w-full rounded-xl bg-white/[0.04] py-1.5 pl-8 pr-3 text-xs text-slate-200 placeholder:text-slate-500 transition-colors hover:bg-white/[0.06] focus:bg-white/[0.07] focus:outline-none focus:ring-1 focus:ring-[#D82D8B]/50"
          />
        </div>

        <div className="shield-scroll min-h-0 flex-1 space-y-3 overflow-y-auto pr-0.5">
          {todaySessions.length > 0 && (
            <div className="space-y-0.5">
              <p className="px-2 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Hôm nay
              </p>
              {todaySessions.map(renderSessionRow)}
            </div>
          )}

          {olderSessions.length > 0 && (
            <div className="space-y-0.5">
              <p className="px-2 pb-0.5 text-[10px] font-semibold uppercase tracking-wider text-slate-500">
                Trước đó
              </p>
              {olderSessions.map(renderSessionRow)}
            </div>
          )}

          {filteredSessions.length === 0 && (
            <p className="px-2 py-4 text-center text-xs text-slate-500">
              Không tìm thấy đoạn chat nào.
            </p>
          )}
        </div>
      </div>

      {/* Minimalist Footer */}
      <div className="mt-2 space-y-2 border-t border-white/[0.07] pt-3">
        <div className="flex items-center gap-2 px-2 text-[11px] font-medium text-emerald-200/90">
          <span
            className={cn(
              "size-2 shrink-0 rounded-full animate-pulse",
              auraDotClass
            )}
          />
          <span className="truncate">Lá chắn AI: Đang bảo vệ 24/7</span>
        </div>

        <button
          type="button"
          onClick={() => {
            onOpenAccount();
            onCloseMobile?.();
          }}
          className="interactive-row group flex w-full items-center justify-between gap-2.5 px-2 py-2 text-left cursor-pointer"
        >
          <div className="flex items-center gap-2.5 min-w-0">
            <div className="relative flex size-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-[#D82D8B]/50 to-[#A50064]/60 text-[11px] font-bold text-white">
              ND
              <span className="absolute -bottom-0.5 -right-0.5 flex size-3.5 items-center justify-center rounded-full bg-emerald-500 text-white">
                <UserCheck className="size-2" />
              </span>
            </div>
            <div className="min-w-0">
              <p className="truncate text-xs font-bold text-white">
                Người Dùng Demo
              </p>
              <p className="truncate text-[10px] text-slate-400">
                {isDemoOfflineMode
                  ? "Mô phỏng Demo"
                  : backendReachable === false
                    ? "Backend ngoại tuyến"
                    : "eKYC · u_demo"}
              </p>
            </div>
          </div>
          <ChevronRight className="size-4 shrink-0 text-slate-500 transition-all group-hover:translate-x-0.5 group-hover:text-pink-300" />
        </button>
      </div>
    </aside>
  );
}
