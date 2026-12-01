"use client";

import * as React from "react";
import {
  AlertCircle,
  AlertTriangle,
  ArrowRight,
  Bot,
  Check,
  CheckCheck,
  Menu,
  Mic,
  MicOff,
  PanelRight,
  QrCode,
  RefreshCw,
  RotateCcw,
  SendHorizontal,
  ShieldAlert,
  Sparkles,
  Upload,
  WifiOff,
  X,
} from "lucide-react";
import { AgentShieldViewport } from "@/components/3d/AgentShieldViewport";
import { ShieldOrbFallback } from "@/components/3d/ShieldOrbFallback";
import { MarkdownMessage } from "@/components/MarkdownMessage";
import { PaymentConfirmCard, formatVnd } from "@/components/PaymentConfirmCard";
import { SafePayLogo } from "@/components/SafePayLogo";
import { cn } from "@/lib/utils";
import {
  API_BASE_URL,
  type ClarifyOption,
  type DraftObject,
} from "@/services/demoService";
import type {
  ChatItem,
  ChatSession,
  ShieldAuraState,
  WalletSourceId,
} from "@/types/chat";

export interface AgentChatProps {
  session: ChatSession;
  balance: number | null;
  activeWallet: WalletSourceId;
  auraState: ShieldAuraState;
  shieldBoost: boolean;
  reducedEffects?: boolean;
  onConfirmHoverChange: (hovered: boolean) => void;
  composerPreset: { key: number; text: string };
  receipt: File | null;
  onReceiptSelect: (event: React.ChangeEvent<HTMLInputElement>) => void;
  onClearReceipt: () => void;
  onSend: (rawText: string, file?: File, option?: ClarifyOption) => void;
  onRetryMessage?: (userItemId: string, text: string) => void;
  onOpenConfirm: (draft: DraftObject) => void;
  onCancelDraft: (draft: DraftObject) => void;
  onResetDemo: () => void;
  isBusy: boolean;
  isSending: boolean;
  isResetting: boolean;
  cancellingTxId: string | null;
  backendReachable: boolean | null;
  isDemoOfflineMode: boolean;
  onRetryBackend: () => void;
  onEnableDemoOffline: () => void;
  onDisableDemoOffline?: () => void;
  onOpenMobileSidebar: () => void;
  onToggleRightVault: () => void;
  showRightVault: boolean;
}

interface QuickActionPill {
  label: string;
  getCommand: (hasReceipt: boolean) => string;
}

const QUICK_ACTIONS: QuickActionPill[] = [
  {
    label: "Chuyển 500k cho Minh",
    getCommand: () => "Chuyển 500k cho Minh",
  },
  {
    label: "Chuyển 500k cho thằng Nam",
    getCommand: () => "Chuyển 500k cho thằng Nam",
  },
  {
    label: "Thanh toán hóa đơn điện",
    getCommand: () => "Thanh toán hóa đơn điện 485k tới STK 9900887766 VCB",
  },
  {
    label: "Chia tiền ăn nhóm 4 người",
    getCommand: (hasReceipt) =>
      hasReceipt
        ? "Chia hóa đơn cho 4 người rồi chuyển cho thằng Nam"
        : "Chuyển 350k tiền ăn nhóm 4 người cho thằng Nam",
  },
  {
    label: "Kiểm tra giao dịch đáng ngờ",
    getCommand: () => "Chuyển 2 triệu tới STK 0000000001 MB",
  },
  {
    label: "Chuyển 50k cho sếp",
    getCommand: () => "Chuyển 50k cho sếp",
  },
];

const HERO_SUGGESTIONS = [
  {
    title: "Chuyển khoản theo biệt danh",
    prompt: "Chuyển 500k cho thằng Nam",
  },
  {
    title: "Kiểm tra trùng tên thông minh",
    prompt: "Chuyển 500k cho Minh",
  },
  {
    title: "Thanh toán hóa đơn điện",
    prompt: "Thanh toán hóa đơn điện 485k tới STK 9900887766 VCB",
  },
  {
    title: "Thử chặn lừa đảo Blacklist",
    prompt: "Chuyển 2 triệu tới STK 0000000001 MB",
  },
];

function getAuraSubtitle(aura: ShieldAuraState, isSending: boolean): string {
  if (isSending || aura === "scanning") {
    return "Đang ẩn danh PII & quét rủi ro đa lớp...";
  }
  if (aura === "verified") {
    return "Giao dịch đã được khóa & xác minh an toàn";
  }
  if (aura === "alert") {
    return "Cảnh báo rủi ro bất thường — Lá chắn đã kích hoạt";
  }
  return "Sẵn sàng hỗ trợ thanh toán...";
}

interface SpeechRecognitionLike {
  lang: string;
  interimResults: boolean;
  maxAlternatives: number;
  onresult:
    | ((event: {
        results: ArrayLike<ArrayLike<{ transcript: string }>>;
      }) => void)
    | null;
  onerror: (() => void) | null;
  onend: (() => void) | null;
  start: () => void;
  stop: () => void;
}

function formatMsgTime(iso: string): string {
  if (!iso) return "";
  try {
    return new Date(iso).toLocaleTimeString("vi-VN", {
      hour: "2-digit",
      minute: "2-digit",
    });
  } catch {
    return "";
  }
}

interface ChatComposerProps {
  initialText: string;
  receipt: File | null;
  isBusy: boolean;
  onReceiptSelect: (event: React.ChangeEvent<HTMLInputElement>) => void;
  onClearReceipt: () => void;
  onSend: (rawText: string, file?: File, option?: ClarifyOption) => void;
}

const ChatComposer = React.memo(function ChatComposer({
  initialText,
  receipt,
  isBusy,
  onReceiptSelect,
  onClearReceipt,
  onSend,
}: ChatComposerProps) {
  const [draftText, setDraftText] = React.useState(initialText);
  const uploadRef = React.useRef<HTMLInputElement>(null);
  const quickRef = React.useRef<HTMLDivElement>(null);
  const recognitionRef = React.useRef<SpeechRecognitionLike | null>(null);
  const [isListening, setIsListening] = React.useState(false);

  React.useEffect(() => {
    const el = quickRef.current;
    if (!el) return;
    const handleWheel = (e: WheelEvent) => {
      if (el.scrollWidth <= el.clientWidth) return;
      if (Math.abs(e.deltaY) > Math.abs(e.deltaX)) {
        e.preventDefault();
        el.scrollLeft += e.deltaY;
      }
    };
    el.addEventListener("wheel", handleWheel, { passive: false });
    return () => el.removeEventListener("wheel", handleWheel);
  }, []);

  React.useEffect(() => {
    return () => {
      recognitionRef.current?.stop();
    };
  }, []);

  const handleToggleVoice = () => {
    if (isListening) {
      recognitionRef.current?.stop();
      setIsListening(false);
      return;
    }

    const win = window as unknown as {
      SpeechRecognition?: new () => SpeechRecognitionLike;
      webkitSpeechRecognition?: new () => SpeechRecognitionLike;
    };
    const SpeechRec = win.SpeechRecognition || win.webkitSpeechRecognition;

    if (!SpeechRec) {
      setIsListening(true);
      window.setTimeout(() => {
        setDraftText("Chuyển 500k cho thằng Nam");
        setIsListening(false);
      }, 1100);
      return;
    }

    try {
      const recognition = new SpeechRec();
      recognition.lang = "vi-VN";
      recognition.interimResults = false;
      recognition.maxAlternatives = 1;
      recognition.onresult = (event) => {
        const transcript = event.results?.[0]?.[0]?.transcript?.trim();
        if (transcript) {
          setDraftText(transcript);
        }
      };
      recognition.onerror = () => setIsListening(false);
      recognition.onend = () => setIsListening(false);
      recognitionRef.current = recognition;
      setIsListening(true);
      recognition.start();
    } catch {
      setIsListening(false);
    }
  };

  const handleFormSubmit = (e: React.FormEvent) => {
    e.preventDefault();
    const clean = draftText.trim();
    if (!clean || isBusy) return;
    setDraftText("");
    onSend(clean, receipt ?? undefined);
  };

  return (
    <footer className="shrink-0 px-4 pt-2 pb-4 sm:px-6">
      <div className="mx-auto w-full max-w-[760px] space-y-2.5">
        {/* Quick-action chips */}
        <div
          ref={quickRef}
          className="quick-scroll flex gap-2 overflow-x-auto pb-0.5"
          aria-label="Gợi ý lệnh nhanh"
        >
          {QUICK_ACTIONS.map((pill) => (
            <button
              key={pill.label}
              type="button"
              disabled={isBusy}
              onClick={() => onSend(pill.getCommand(Boolean(receipt)))}
              className="interactive-chip shrink-0 px-3.5 py-1.5 text-xs font-medium text-slate-200 hover:text-white disabled:opacity-45 cursor-pointer"
            >
              {pill.label}
            </button>
          ))}
        </div>

        {receipt && (
          <div className="inline-flex max-w-full items-center gap-2 rounded-full bg-[#D82D8B]/18 px-3 py-1 text-xs text-pink-100">
            <QrCode className="size-3.5 shrink-0 text-pink-300" />
            <span className="truncate">{receipt.name}</span>
            <button
              type="button"
              aria-label="Bỏ ảnh hóa đơn"
              disabled={isBusy}
              onClick={onClearReceipt}
              className="rounded-full p-0.5 hover:bg-white/15 cursor-pointer"
            >
              <X className="size-3.5" />
            </button>
          </div>
        )}

        {/* Single Unified Command Capsule (no heavy backdrop blur for snappy typing) */}
        <form
          onSubmit={handleFormSubmit}
          className="flex items-center gap-1.5 rounded-full border border-white/[0.1] bg-[#180b24]/95 p-1.5 transition-colors duration-150 hover:border-white/20 focus-within:border-[#D82D8B]/60 focus-within:shadow-[0_0_18px_rgba(216,45,139,0.2)]"
        >
          <input
            ref={uploadRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            onChange={onReceiptSelect}
            hidden
          />

          <button
            type="button"
            aria-label="Tải ảnh hóa đơn hoặc mã QR"
            title="Tải ảnh hóa đơn / QR"
            disabled={isBusy}
            onClick={() => uploadRef.current?.click()}
            className="flex size-9 shrink-0 items-center justify-center rounded-full text-slate-400 transition-colors hover:bg-[#D82D8B]/20 hover:text-pink-200 disabled:opacity-45 cursor-pointer"
          >
            <Upload className="size-4" />
          </button>

          <input
            type="text"
            value={draftText}
            onChange={(e) => setDraftText(e.target.value)}
            placeholder={
              receipt
                ? "Chia hóa đơn cho 4 người rồi chuyển cho thằng Nam..."
                : "Nhập lệnh thanh toán hoặc hỏi trợ lý AI..."
            }
            disabled={isBusy}
            className="min-w-0 flex-1 bg-transparent px-2 text-sm text-white placeholder:text-slate-400 focus:outline-none disabled:opacity-50"
          />

          <button
            type="button"
            aria-label={
              isListening ? "Dừng ghi âm" : "Nhập lệnh bằng giọng nói"
            }
            title="Ra lệnh giọng nói"
            disabled={isBusy}
            onClick={handleToggleVoice}
            className={cn(
              "flex h-9 shrink-0 items-center justify-center gap-1 rounded-full px-2.5 transition-colors cursor-pointer",
              isListening
                ? "bg-fuchsia-500/25 text-fuchsia-100 shadow-[0_0_14px_rgba(216,45,139,0.45)]"
                : "text-slate-400 hover:bg-[#D82D8B]/20 hover:text-pink-200"
            )}
          >
            {isListening ? (
              <>
                <MicOff className="size-4" />
                <span className="flex items-center gap-0.5">
                  <span className="h-2 w-0.5 animate-pulse rounded-full bg-fuchsia-300" />
                  <span className="h-3.5 w-0.5 animate-pulse rounded-full bg-pink-300" />
                  <span className="h-2.5 w-0.5 animate-pulse rounded-full bg-fuchsia-300" />
                </span>
              </>
            ) : (
              <Mic className="size-4" />
            )}
          </button>

          <button
            type="submit"
            disabled={isBusy || !draftText.trim()}
            aria-label="Gửi lệnh"
            className="btn-momo-shine flex size-9 shrink-0 items-center justify-center text-white transition-transform active:scale-95 disabled:opacity-40 cursor-pointer"
          >
            <SendHorizontal className="size-4" />
          </button>
        </form>
      </div>
    </footer>
  );
});

export const AgentChat = React.memo(function AgentChat({
  session,
  balance,
  activeWallet,
  auraState,
  shieldBoost,
  reducedEffects = true,
  onConfirmHoverChange,
  composerPreset,
  receipt,
  onReceiptSelect,
  onClearReceipt,
  onSend,
  onRetryMessage,
  onOpenConfirm,
  onCancelDraft,
  onResetDemo,
  isBusy,
  isSending,
  isResetting,
  cancellingTxId,
  backendReachable,
  isDemoOfflineMode,
  onRetryBackend,
  onEnableDemoOffline,
  onDisableDemoOffline,
  onOpenMobileSidebar,
  onToggleRightVault,
  showRightVault,
}: AgentChatProps) {
  const listEndRef = React.useRef<HTMLDivElement>(null);

  const hasMessages = session.items.length > 0;

  React.useEffect(() => {
    listEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [session.items.length, isSending]);

  const statusSubtitle = getAuraSubtitle(auraState, isSending);

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      {/* Minimalist Seamless Header */}
      <header className="flex h-14 shrink-0 items-center justify-between gap-3 border-b border-white/[0.06] px-4 sm:px-6">
        <div className="flex items-center gap-2.5 min-w-0">
          <button
            type="button"
            onClick={onOpenMobileSidebar}
            aria-label="Mở thanh điều hướng"
            className="flex size-8 shrink-0 items-center justify-center rounded-full text-slate-300 transition hover:bg-[#D82D8B]/15 hover:text-white lg:hidden cursor-pointer"
          >
            <Menu className="size-4" />
          </button>

          {hasMessages ? (
            <div className="shrink-0">
              <ShieldOrbFallback
                variant="compact"
                state={auraState}
                boost={shieldBoost}
              />
            </div>
          ) : (
            <SafePayLogo size={34} />
          )}

          <div className="min-w-0">
            <div className="flex items-center gap-2">
              <h1 className="truncate text-sm font-bold tracking-tight text-white">
                {hasMessages ? session.title : "SafePay Agent"}
              </h1>
              <span className="hidden sm:inline text-[11px] font-medium text-pink-300/80">
                · {isDemoOfflineMode ? "Sandbox Demo" : "Zero-PII AI"}
              </span>
            </div>
            <p className="truncate text-[11px] text-slate-400">
              {statusSubtitle}
            </p>
          </div>
        </div>

        <div className="flex items-center gap-2 shrink-0">
          <span className="hidden md:inline-flex items-center gap-1.5 text-xs text-slate-400 mr-1">
            Số dư:
            <strong className="font-mono font-bold text-pink-200">
              {balance == null ? "—" : formatVnd(balance)}
            </strong>
          </span>

          <button
            type="button"
            disabled={isBusy}
            onClick={onResetDemo}
            className="interactive-chip inline-flex h-8 items-center gap-1.5 px-3 text-xs font-semibold text-slate-200 hover:text-white disabled:opacity-45 cursor-pointer"
          >
            <RotateCcw
              className={cn("size-3.5", isResetting && "animate-spin")}
            />
            <span className="hidden sm:inline">Reset Demo</span>
          </button>

          <button
            type="button"
            onClick={onToggleRightVault}
            aria-label={
              showRightVault
                ? "Ẩn bảng Ví & Lá chắn"
                : "Hiện bảng Ví & Lá chắn"
            }
            className={cn(
              "flex size-8 items-center justify-center rounded-full transition cursor-pointer",
              showRightVault
                ? "bg-[#D82D8B]/18 text-pink-200 hover:bg-[#D82D8B]/28"
                : "text-slate-400 hover:bg-white/[0.08] hover:text-white"
            )}
          >
            <PanelRight className="size-4" />
          </button>
        </div>
      </header>

      {/* Optional Offline Backend Banner (sleek inline bar) */}
      {!isDemoOfflineMode && backendReachable === false && (
        <div className="mx-auto mt-3 flex w-[calc(100%-2rem)] max-w-[760px] flex-wrap items-center justify-between gap-2 rounded-2xl border border-amber-400/25 bg-amber-500/10 px-3.5 py-2 text-xs text-amber-100">
          <div className="flex items-center gap-2">
            <WifiOff className="size-4 shrink-0 text-amber-300" />
            <span>
              Chưa kết nối được Live Backend (
              <code className="font-mono">{API_BASE_URL}</code>) — máy chủ có
              thể đang khởi động. Bấm Thử lại hoặc bật mô phỏng để trải nghiệm
              ngay.
            </span>
          </div>
          <div className="flex items-center gap-2">
            <button
              type="button"
              onClick={onRetryBackend}
              className="inline-flex items-center gap-1 rounded-full px-2.5 py-1 text-[11px] font-semibold text-amber-100 transition hover:bg-white/10 cursor-pointer"
            >
              <RefreshCw className="size-3" /> Thử lại
            </button>
            <button
              type="button"
              onClick={onEnableDemoOffline}
              className="btn-momo-shine px-3 py-1 text-[11px] font-bold text-white cursor-pointer"
            >
              Bật Mô phỏng Demo
            </button>
          </div>
        </div>
      )}

      {isDemoOfflineMode && (
        <div className="mx-4 mt-3 flex flex-wrap items-center justify-between gap-2 rounded-2xl border border-pink-400/25 bg-[#D82D8B]/10 px-3.5 py-2 text-xs text-pink-100 sm:mx-6">
          <div className="flex items-center gap-2">
            <Sparkles className="size-4 shrink-0 text-pink-300" />
            <span>
              Đang chạy <strong>Chế độ Mô phỏng Offline</strong> (chưa dùng Gemini AI) — kết nối Live Backend để trò chuyện tự do với AI.
            </span>
          </div>
          {onDisableDemoOffline && (
            <button
              type="button"
              onClick={onDisableDemoOffline}
              className="rounded-full border border-pink-300/35 bg-white/10 px-3 py-1 text-[11px] font-semibold text-white transition hover:bg-white/20 cursor-pointer"
            >
              Chuyển sang Live Backend
            </button>
          )}
        </div>
      )}

      {/* Conversational Stream */}
      <main className="shield-scroll min-h-0 flex-1 overflow-y-auto overscroll-contain px-4 py-5 sm:px-6">
        <div className="mx-auto flex w-full max-w-[760px] flex-col gap-5">
          {!hasMessages ? (
            <div className="flex flex-col items-center justify-center pt-4 pb-2 text-center">
              <div className="relative flex items-center justify-center">
                <div
                  aria-hidden="true"
                  style={{
                    background:
                      "radial-gradient(circle, rgba(216,45,139,0.22) 0%, transparent 70%)",
                  }}
                  className="pointer-events-none absolute size-56 rounded-full"
                />
                <AgentShieldViewport
                  variant="hero"
                  state={auraState}
                  boost={shieldBoost}
                  reducedEffects={reducedEffects}
                />
              </div>

              <h2 className="mt-2 text-xl font-extrabold tracking-tight text-white sm:text-2xl">
                Xin chào! Tôi là SafePay Agent
              </h2>
              <p className="mt-1.5 max-w-md text-xs leading-relaxed text-slate-400 sm:text-sm">
                Ra lệnh chuyển tiền tự nhiên bằng tiếng Việt, chia hóa đơn hoặc
                kiểm tra tài khoản đáng ngờ với Lá chắn bảo mật 3D.
              </p>

              {/* Minimalist borderless starter prompts with hover lift + arrow slide */}
              <div className="mt-6 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
                {HERO_SUGGESTIONS.map((item) => (
                  <button
                    key={item.title}
                    type="button"
                    disabled={isBusy}
                    onClick={() => onSend(item.prompt)}
                    className="group flex items-center justify-between gap-3 rounded-2xl border border-white/[0.06] bg-white/[0.03] px-4 py-3 text-left transition-all duration-150 hover:-translate-y-0.5 hover:border-[#D82D8B]/45 hover:bg-[#D82D8B]/12 hover:shadow-[0_10px_24px_rgba(216,45,139,0.18)] disabled:opacity-50 cursor-pointer"
                  >
                    <div className="min-w-0">
                      <p className="text-xs font-bold text-slate-100 group-hover:text-white">
                        {item.title}
                      </p>
                      <p className="mt-0.5 truncate text-[11px] text-slate-400 group-hover:text-pink-200/80">
                        “{item.prompt}”
                      </p>
                    </div>
                    <ArrowRight className="size-4 shrink-0 text-slate-500 transition-all group-hover:translate-x-1 group-hover:text-pink-300" />
                  </button>
                ))}
              </div>
            </div>
          ) : (
            <div className="flex flex-col gap-5">
              {session.items.map((item: ChatItem) => {
                if (item.kind === "user") {
                  const status = item.deliveryStatus ?? "sent";
                  const msgTime = formatMsgTime(item.timestamp);
                  return (
                    <div
                      key={item.id}
                      className="flex flex-col items-end gap-1"
                    >
                      <div className="bubble-user-msg max-w-[85%] sm:max-w-[72%] px-4 py-2.5 text-sm font-medium text-white break-words">
                        <p className="whitespace-pre-wrap">{item.text}</p>
                        {item.receiptName && (
                          <div className="mt-1 inline-flex items-center gap-1.5 text-[11px] text-pink-100/90">
                            <QrCode className="size-3" />
                            {item.receiptName}
                          </div>
                        )}
                      </div>

                      <div className="flex items-center gap-1.5 pr-1 text-[10px]">
                        {status === "sending" ? (
                          <span className="inline-flex items-center gap-1 text-slate-400">
                            <Check className="size-3 animate-pulse text-pink-300" />
                            Đang gửi...
                          </span>
                        ) : status === "failed" ? (
                          <span className="inline-flex items-center gap-1.5 text-amber-300">
                            <AlertCircle className="size-3" />
                            <span>Gửi thất bại</span>
                            {onRetryMessage && (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => onRetryMessage(item.id, item.text)}
                                className="font-semibold text-pink-300 underline underline-offset-2 hover:text-pink-200 disabled:opacity-50 cursor-pointer"
                              >
                                Thử lại
                              </button>
                            )}
                          </span>
                        ) : (
                          <span className="inline-flex items-center gap-1 text-slate-400">
                            <CheckCheck className="size-3.5 text-pink-300" />
                            <span>Đã gửi</span>
                            {msgTime && (
                              <span className="text-slate-500">· {msgTime}</span>
                            )}
                          </span>
                        )}
                      </div>
                    </div>
                  );
                }

                if (item.kind === "notice") {
                  const isBlockedNotice = item.decision === "BLOCK_ANOMALY";
                  return (
                    <div
                      key={item.id}
                      className="flex items-start gap-3"
                    >
                      <div
                        className={cn(
                          "mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-full",
                          isBlockedNotice
                            ? "bg-amber-500/20 text-amber-300"
                            : "bg-[#D82D8B]/20 text-pink-200"
                        )}
                      >
                        {isBlockedNotice ? (
                          <ShieldAlert className="size-4" />
                        ) : (
                          <Bot className="size-4" />
                        )}
                      </div>

                      <div className="min-w-0 flex-1 space-y-2.5 pt-0.5">
                        <div className="flex items-center gap-2 text-xs font-bold text-white">
                          <span>SafePay Agent</span>
                          {isBlockedNotice && (
                            <span className="inline-flex items-center gap-1 rounded-full bg-amber-500/18 px-2 py-0.5 text-[10px] text-amber-200">
                              <AlertTriangle className="size-3" /> Chặn rủi ro
                            </span>
                          )}
                          {item.gatekeeperLatencyMs != null && (
                            <span className="inline-flex items-center rounded-full bg-white/[0.06] px-2 py-0.5 font-mono text-[10px] font-medium text-pink-200">
                              ONNX · {item.gatekeeperLatencyMs.toFixed(1)}ms
                            </span>
                          )}
                        </div>

                        <MarkdownMessage content={item.text} />

                        {item.xaiReasons && item.xaiReasons.length > 0 && (
                          <ul
                            className={cn(
                              "space-y-1 border-l-2 pl-3 text-[11px]",
                              isBlockedNotice
                                ? "border-amber-400/60 text-amber-100/90"
                                : "border-pink-400/40 text-slate-300"
                            )}
                          >
                            {item.xaiReasons.map((reason, idx) => (
                              <li key={idx}>{reason}</li>
                            ))}
                          </ul>
                        )}

                        {item.id === session.clarifyId &&
                          item.options &&
                          item.options.length > 0 && (
                            <div className="flex flex-wrap gap-2 pt-0.5">
                              {item.options.map((option) => (
                                <button
                                  key={
                                    option.contact_id ??
                                    option.amount ??
                                    option.label
                                  }
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() =>
                                    onSend(option.label, undefined, option)
                                  }
                                  className="interactive-chip px-3.5 py-1.5 text-xs font-semibold text-pink-100 hover:text-white disabled:opacity-50 cursor-pointer"
                                >
                                  {option.label}
                                </button>
                              ))}
                            </div>
                          )}
                      </div>
                    </div>
                  );
                }

                // Draft / Payment Confirm Widget
                return (
                  <div
                    key={item.id}
                    className="flex items-start gap-3"
                  >
                    <div className="mt-0.5 flex size-8 shrink-0 items-center justify-center rounded-full bg-[#D82D8B]/20 text-pink-200">
                      <Bot className="size-4" />
                    </div>
                    <div className="min-w-0 flex-1 space-y-2">
                      <div className="flex items-center gap-2 text-xs font-semibold text-slate-300">
                        <span>SafePay Agent</span>
                        <span className="text-[11px] font-normal text-slate-500">
                          {item.decision === "BLOCK_ANOMALY"
                            ? "Đã khóa giao dịch nghi vấn"
                            : item.decision === "PASS_AUTO"
                              ? "Đã tự động thực thi an toàn"
                              : "Đã đối chiếu Raw Draft DB"}
                        </span>
                      </div>

                      <PaymentConfirmCard
                        draft={item.draft}
                        walletSource={item.walletSource ?? activeWallet}
                        riskScore={item.riskScore}
                        xaiReasons={item.xaiReasons}
                        gatekeeperLatencyMs={item.gatekeeperLatencyMs}
                        onConfirmClick={onOpenConfirm}
                        onCancelClick={onCancelDraft}
                        onConfirmHoverChange={onConfirmHoverChange}
                        isCancelling={cancellingTxId === item.draft.tx_id}
                        actionsDisabled={isBusy}
                      />
                    </div>
                  </div>
                );
              })}
            </div>
          )}

          {isSending && (
            <div className="flex items-center gap-3">
              <div className="flex size-8 shrink-0 items-center justify-center rounded-full bg-fuchsia-500/20 text-fuchsia-300">
                <Bot className="size-4 animate-pulse" />
              </div>
              <div className="flex items-center gap-2 text-xs font-medium text-fuchsia-200">
                <span className="size-2 rounded-full bg-fuchsia-400 animate-pulse" />
                Đang ẩn danh PII &amp; chạy Lá chắn kiểm duyệt AI...
              </div>
            </div>
          )}

          <div ref={listEndRef} />
        </div>
      </main>

      <ChatComposer
        key={composerPreset.key}
        initialText={composerPreset.text}
        receipt={receipt}
        isBusy={isBusy}
        onReceiptSelect={onReceiptSelect}
        onClearReceipt={onClearReceipt}
        onSend={onSend}
      />
    </div>
  );
});
