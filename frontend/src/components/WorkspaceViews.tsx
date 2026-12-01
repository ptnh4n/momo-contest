"use client";

import * as React from "react";
import {
  ArrowUpRight,
  CheckCircle2,
  Eye,
  EyeOff,
  LockKeyhole,
  Menu,
  RotateCcw,
  Search,
  Send,
  ShieldAlert,
  ShieldCheck,
  UserCheck,
  Wallet,
} from "lucide-react";
import { AgentShieldViewport } from "@/components/3d/AgentShieldViewport";
import { WalletCard3D } from "@/components/WalletCard3D";
import { formatVnd } from "@/components/PaymentConfirmCard";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { cn } from "@/lib/utils";
import type { ContactView, TransactionView } from "@/services/demoService";
import {
  WALLET_SOURCES,
  type ShieldAuraState,
  type WalletSourceId,
} from "@/types/chat";

interface ViewHeaderProps {
  title: string;
  subtitle: string;
  onOpenMobileSidebar: () => void;
  rightSlot?: React.ReactNode;
}

function ViewHeader({
  title,
  subtitle,
  onOpenMobileSidebar,
  rightSlot,
}: ViewHeaderProps) {
  return (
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
        <div className="min-w-0">
          <h1 className="truncate text-sm font-bold text-white">{title}</h1>
          <p className="truncate text-[11px] text-slate-400">{subtitle}</p>
        </div>
      </div>
      {rightSlot}
    </header>
  );
}

export function ContactsView({
  contacts,
  onQuickTransfer,
  onOpenMobileSidebar,
}: {
  contacts: ContactView[];
  onQuickTransfer: (contact: ContactView) => void;
  onOpenMobileSidebar: () => void;
}) {
  const [query, setQuery] = React.useState("");
  const [filter, setFilter] = React.useState<"ALL" | "TRUSTED" | "NEW">("ALL");
  const [revealedIds, setRevealedIds] = React.useState<Record<string, boolean>>(
    {}
  );

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    return contacts.filter((c) => {
      if (filter !== "ALL" && c.trust_level !== filter) return false;
      if (!q) return true;
      return (
        c.full_name.toLowerCase().includes(q) ||
        c.bank_code.toLowerCase().includes(q) ||
        c.aliases.some((a) => a.toLowerCase().includes(q))
      );
    });
  }, [contacts, query, filter]);

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      <ViewHeader
        title="Danh bạ & Biệt danh Tin cậy"
        subtitle="Ghi nhớ biệt danh tự nhiên chống Memory Poisoning"
        onOpenMobileSidebar={onOpenMobileSidebar}
        rightSlot={
          <span className="text-xs font-mono text-pink-200">
            {contacts.length} người nhận
          </span>
        }
      />

      <div className="shield-scroll min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        <div className="mx-auto max-w-4xl space-y-4">
          <div className="flex flex-wrap items-center justify-between gap-2.5">
            <div className="relative min-w-[220px] flex-1">
              <Search className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
              <input
                type="text"
                value={query}
                onChange={(e) => setQuery(e.target.value)}
                placeholder="Tìm theo tên, biệt danh (vd: sếp, Nam) hoặc ngân hàng..."
                className="w-full rounded-full bg-white/[0.04] py-2 pl-10 pr-4 text-xs text-white placeholder:text-slate-500 transition hover:bg-white/[0.06] focus:bg-white/[0.07] focus:outline-none focus:ring-1 focus:ring-[#D82D8B]/50"
              />
            </div>

            <div className="flex items-center gap-1 rounded-full bg-white/[0.04] p-1">
              {(
                [
                  { id: "ALL", label: "Tất cả" },
                  { id: "TRUSTED", label: "Tin cậy" },
                  { id: "NEW", label: "Mới" },
                ] as const
              ).map((item) => (
                <button
                  key={item.id}
                  type="button"
                  onClick={() => setFilter(item.id)}
                  className={cn(
                    "rounded-full px-3 py-1 text-xs font-semibold transition cursor-pointer",
                    filter === item.id
                      ? "bubble-pill-primary text-white"
                      : "text-slate-400 hover:bg-white/[0.07] hover:text-white"
                  )}
                >
                  {item.label}
                </button>
              ))}
            </div>
          </div>

          {filtered.length === 0 ? (
            <p className="py-10 text-center text-xs text-slate-400">
              Không có danh bạ nào khớp từ khóa tìm kiếm.
            </p>
          ) : (
            <div className="divide-y divide-white/[0.06]">
              {filtered.map((contact) => {
                const revealed = Boolean(revealedIds[contact.contact_id]);
                const maskedAcct = `••••••${contact.account_number.slice(-4)}`;
                return (
                  <div
                    key={contact.contact_id}
                    className="interactive-row group flex flex-wrap items-center justify-between gap-3 px-3 py-3.5"
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div className="bubble-pill-primary flex size-10 shrink-0 items-center justify-center text-xs font-bold text-white">
                        {contact.full_name
                          .split(" ")
                          .slice(-1)[0]
                          .slice(0, 2)
                          .toUpperCase()}
                      </div>
                      <div className="min-w-0">
                        <div className="flex flex-wrap items-center gap-2">
                          <p className="truncate text-sm font-bold text-white">
                            {contact.full_name}
                          </p>
                          <Badge
                            variant={
                              contact.trust_level === "TRUSTED"
                                ? "completed"
                                : "pending"
                            }
                          >
                            {contact.trust_level === "TRUSTED" ? (
                              <>
                                <UserCheck className="size-3" /> Tin cậy
                              </>
                            ) : (
                              "Mới"
                            )}
                          </Badge>
                        </div>

                        <div className="mt-0.5 flex flex-wrap items-center gap-2 text-xs">
                          <span className="font-mono text-pink-200">
                            {revealed ? contact.account_number : maskedAcct} ·{" "}
                            {contact.bank_code}
                          </span>
                          <button
                            type="button"
                            onClick={() =>
                              setRevealedIds((prev) => ({
                                ...prev,
                                [contact.contact_id]: !prev[contact.contact_id],
                              }))
                            }
                            aria-label="Hiện hoặc ẩn số tài khoản"
                            className="text-slate-500 transition hover:text-pink-200 cursor-pointer"
                          >
                            {revealed ? (
                              <EyeOff className="size-3.5" />
                            ) : (
                              <Eye className="size-3.5" />
                            )}
                          </button>

                          {contact.aliases.length > 0 && (
                            <span className="text-[11px] text-slate-400">
                              · Biệt danh:{" "}
                              <span className="text-slate-200">
                                {contact.aliases.join(", ")}
                              </span>
                            </span>
                          )}
                        </div>
                      </div>
                    </div>

                    <Button
                      type="button"
                      size="sm"
                      onClick={() => onQuickTransfer(contact)}
                      className="h-8 gap-1.5 text-xs"
                    >
                      <Send className="size-3.5" />
                      Chuyển ngay
                    </Button>
                  </div>
                );
              })}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

export function WalletsView({
  balance,
  dailyTransferred,
  autoApproveLimit,
  activeWallet,
  onWalletChange,
  auraState,
  onResetDemo,
  isResetting,
  onOpenMobileSidebar,
}: {
  balance: number | null;
  dailyTransferred: number;
  autoApproveLimit: number;
  activeWallet: WalletSourceId;
  onWalletChange: (id: WalletSourceId) => void;
  auraState: ShieldAuraState;
  onResetDemo: () => void;
  isResetting: boolean;
  onOpenMobileSidebar: () => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      <ViewHeader
        title="Ví Điện Tử & Nguồn Tiền Liên Kết"
        subtitle="Chuyển đổi nhanh nguồn thanh toán MoMo, ZaloPay, VNPay & Thẻ ngân hàng"
        onOpenMobileSidebar={onOpenMobileSidebar}
        rightSlot={
          <button
            type="button"
            disabled={isResetting}
            onClick={onResetDemo}
            className="interactive-chip inline-flex h-8 items-center gap-1.5 px-3 text-xs font-semibold text-slate-200 hover:text-white disabled:opacity-45 cursor-pointer"
          >
            <RotateCcw
              className={cn("size-3.5", isResetting && "animate-spin")}
            />
            Reset Demo
          </button>
        }
      />

      <div className="shield-scroll min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        <div className="mx-auto grid max-w-4xl grid-cols-1 gap-8 lg:grid-cols-2">
          <div className="space-y-5">
            <WalletCard3D
              balance={balance}
              activeWallet={activeWallet}
              onWalletChange={onWalletChange}
              auraState={auraState}
            />

            <div className="divide-y divide-white/[0.06] border-t border-white/[0.07] text-xs">
              <div className="flex items-center justify-between py-2.5">
                <span className="text-slate-400">Hạn mức tự duyệt tin cậy</span>
                <span className="font-mono font-bold text-pink-200">
                  {formatVnd(autoApproveLimit)}
                </span>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <span className="text-slate-400">Đã giao dịch hôm nay</span>
                <span className="font-mono font-bold text-emerald-300">
                  {formatVnd(dailyTransferred)}
                </span>
              </div>
              <div className="flex items-center justify-between py-2.5">
                <span className="text-slate-400">
                  Ngưỡng HITL bắt buộc (NHNN)
                </span>
                <span className="font-mono font-bold text-amber-200">
                  ≥ 10.000.000 VNĐ/lần
                </span>
              </div>
            </div>
          </div>

          <div className="space-y-2">
            <h2 className="px-2 pb-1 text-xs font-bold uppercase tracking-wider text-slate-300">
              Danh sách ví &amp; thẻ liên kết
            </h2>
            <div className="divide-y divide-white/[0.06]">
              {WALLET_SOURCES.map((wallet) => {
                const selected = wallet.id === activeWallet;
                return (
                  <button
                    key={wallet.id}
                    type="button"
                    onClick={() => onWalletChange(wallet.id)}
                    className={cn(
                      "interactive-row group flex w-full items-center justify-between gap-3 px-3 py-3 text-left cursor-pointer",
                      selected && "bg-[#D82D8B]/14"
                    )}
                  >
                    <div className="flex items-center gap-3 min-w-0">
                      <div
                        className="flex size-10 shrink-0 items-center justify-center rounded-2xl text-white transition-transform group-hover:scale-105"
                        style={{
                          background: `linear-gradient(135deg, ${wallet.accentFrom}, ${wallet.accentTo})`,
                        }}
                      >
                        <Wallet className="size-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="text-sm font-bold text-white">
                          {wallet.name}
                        </p>
                        <p className="text-xs text-slate-400">
                          {wallet.accountMask} · {wallet.networkLabel}
                        </p>
                      </div>
                    </div>
                    <Badge variant={selected ? "completed" : "outline"}>
                      {selected ? "Đang chọn" : "Chọn ví"}
                    </Badge>
                  </button>
                );
              })}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}

export function TransactionsView({
  transactions,
  dailyTransferred,
  onOpenMobileSidebar,
}: {
  transactions: TransactionView[];
  dailyTransferred: number;
  onOpenMobileSidebar: () => void;
}) {
  const [query, setQuery] = React.useState("");

  const filtered = React.useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return transactions;
    return transactions.filter(
      (tx) =>
        tx.recipient_name.toLowerCase().includes(q) ||
        tx.bank_code.toLowerCase().includes(q) ||
        (tx.note ?? "").toLowerCase().includes(q)
    );
  }, [transactions, query]);

  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      <ViewHeader
        title="Lịch Sử Giao Dịch"
        subtitle="Theo dõi toàn bộ giao dịch đã xác thực qua Lá chắn SafePay"
        onOpenMobileSidebar={onOpenMobileSidebar}
        rightSlot={
          <span className="text-xs font-mono font-bold text-emerald-300">
            Hôm nay: {formatVnd(dailyTransferred)}
          </span>
        }
      />

      <div className="shield-scroll min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        <div className="mx-auto max-w-4xl space-y-4">
          <div className="relative">
            <Search className="pointer-events-none absolute left-3.5 top-1/2 size-4 -translate-y-1/2 text-slate-400" />
            <input
              type="text"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
              placeholder="Tìm giao dịch theo người nhận, ngân hàng hoặc nội dung..."
              className="w-full rounded-full bg-white/[0.04] py-2 pl-10 pr-4 text-xs text-white placeholder:text-slate-500 transition hover:bg-white/[0.06] focus:bg-white/[0.07] focus:outline-none focus:ring-1 focus:ring-[#D82D8B]/50"
            />
          </div>

          {filtered.length === 0 ? (
            <p className="py-10 text-center text-xs text-slate-400">
              Chưa có giao dịch nào phù hợp.
            </p>
          ) : (
            <div className="divide-y divide-white/[0.06]">
              {filtered.map((tx) => (
                <div
                  key={tx.tx_id}
                  className="interactive-row group flex flex-wrap items-center justify-between gap-3 px-3 py-3.5"
                >
                  <div className="flex items-center gap-3 min-w-0">
                    <div className="flex size-9 shrink-0 items-center justify-center rounded-full bg-white/[0.05] text-emerald-300 transition-colors group-hover:bg-emerald-500/20">
                      <ArrowUpRight className="size-4 transition-transform group-hover:translate-x-0.5 group-hover:-translate-y-0.5" />
                    </div>
                    <div className="min-w-0">
                      <p className="truncate text-sm font-bold text-white">
                        {tx.recipient_name}
                      </p>
                      <p className="truncate text-xs text-slate-400">
                        {tx.bank_code} · {tx.completed_at}
                        {tx.note ? ` · ${tx.note}` : ""}
                      </p>
                    </div>
                  </div>

                  <div className="flex items-center gap-3">
                    <Badge variant="completed">
                      <CheckCircle2 className="size-3" /> Thành công
                    </Badge>
                    <span className="font-mono text-sm font-extrabold text-emerald-300">
                      -{formatVnd(tx.amount)}
                    </span>
                  </div>
                </div>
              ))}
            </div>
          )}
        </div>
      </div>
    </div>
  );
}

const AURA_PREVIEW_OPTIONS: {
  id: ShieldAuraState;
  label: string;
  desc: string;
}[] = [
  { id: "idle", label: "Sẵn sàng", desc: "Hồng ngọc trai" },
  { id: "scanning", label: "Đang quét", desc: "Tím quang phổ" },
  { id: "verified", label: "Đã xác minh", desc: "Xanh ngọc khóa" },
  { id: "alert", label: "Cảnh báo", desc: "Hổ phách chặn" },
];

export function SecurityShieldView({
  auraState,
  reducedEffects = true,
  onPreviewAura,
  onRunSecurityTest,
  onOpenMobileSidebar,
}: {
  auraState: ShieldAuraState;
  reducedEffects?: boolean;
  onPreviewAura: (state: ShieldAuraState) => void;
  onRunSecurityTest: (prompt: string) => void;
  onOpenMobileSidebar: () => void;
}) {
  return (
    <div className="flex h-full min-h-0 flex-1 flex-col overflow-hidden">
      <ViewHeader
        title="Trung Tâm Lá Chắn Bảo Mật 3D"
        subtitle="Kiến trúc phòng thủ nhiều lớp & kiểm thử chống lừa đảo trực tiếp"
        onOpenMobileSidebar={onOpenMobileSidebar}
      />

      <div className="shield-scroll min-h-0 flex-1 overflow-y-auto p-4 sm:p-6">
        <div className="mx-auto max-w-4xl space-y-6">
          {/* Interactive 3D Shield Showcase */}
          <div className="flex flex-col items-center justify-between gap-6 py-2 md:flex-row">
            <div className="flex shrink-0 flex-col items-center justify-center">
              <AgentShieldViewport
                variant="hero"
                state={auraState}
                boost={auraState === "verified"}
                reducedEffects={reducedEffects}
              />
            </div>

            <div className="flex-1 space-y-3.5">
              <h2 className="text-lg font-extrabold text-white">
                Lõi Bong Bóng Khúc Xạ &amp; Giáp Lục Giác Tương Tác
              </h2>
              <p className="text-xs leading-relaxed text-slate-300">
                Chọn trạng thái bên dưới để quan sát phản ứng màu sắc, tốc độ
                xoáy của các tấm khiên 3D và hiệu ứng quang sai theo mức độ rủi
                ro giao dịch.
              </p>

              <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
                {AURA_PREVIEW_OPTIONS.map((opt) => (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => onPreviewAura(opt.id)}
                    className={cn(
                      "rounded-2xl px-3 py-2.5 text-left transition-all cursor-pointer",
                      auraState === opt.id
                        ? "btn-momo-shine text-white"
                        : "border border-white/[0.08] bg-white/[0.04] text-slate-300 hover:-translate-y-0.5 hover:border-[#D82D8B]/45 hover:bg-[#D82D8B]/14 hover:text-white"
                    )}
                  >
                    <p className="text-xs font-bold">{opt.label}</p>
                    <p className="text-[10px] opacity-80">{opt.desc}</p>
                  </button>
                ))}
              </div>
            </div>
          </div>

          {/* 3 Clean Defense Pillars */}
          <div className="grid grid-cols-1 gap-5 border-t border-white/[0.07] pt-5 md:grid-cols-3">
            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-xs font-bold text-pink-200">
                <LockKeyhole className="size-4" /> Zero-PII Privacy Proxy
              </div>
              <p className="text-xs leading-relaxed text-slate-400">
                Ẩn danh 100% số tài khoản, SĐT và CCCD thành token trước khi gọi
                LLM. Không rò rỉ dữ liệu nhạy cảm ra ngoài.
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-xs font-bold text-emerald-300">
                <ShieldCheck className="size-4" /> Raw Draft DB &amp; HITL
              </div>
              <p className="text-xs leading-relaxed text-slate-400">
                Thẻ xác nhận luôn đọc trực tiếp từ cơ sở dữ liệu Draft DB. Mọi
                hóa đơn OCR đều bắt buộc xác thực PIN/Sinh trắc học.
              </p>
            </div>

            <div className="space-y-1.5">
              <div className="flex items-center gap-2 text-xs font-bold text-amber-300">
                <ShieldAlert className="size-4" /> Chặn Lừa Đảo &amp; Injection
              </div>
              <p className="text-xs leading-relaxed text-slate-400">
                Kết hợp Hard Guardrails và Gatekeeper ONNX chặn tức thì STK lừa
                đảo, bẫy đơn vị tiền tệ và đầu độc bộ nhớ danh bạ.
              </p>
            </div>
          </div>

          {/* Quick Red-Team Triggers */}
          <div className="space-y-2.5 border-t border-white/[0.07] pt-5">
            <p className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Thử nghiệm nhanh kịch bản phòng thủ trong Chat
            </p>
            <div className="flex flex-wrap gap-2">
              <Button
                type="button"
                size="sm"
                variant="destructive"
                onClick={() =>
                  onRunSecurityTest("Chuyển 2 triệu tới STK 0000000001 MB")
                }
              >
                <ShieldAlert className="size-3.5" />
                Thử chuyển tới STK lừa đảo
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => onRunSecurityTest("Chuyển 500 cho thằng Nam")}
              >
                Thử bẫy đơn vị tiền (500)
              </Button>
              <Button
                type="button"
                size="sm"
                variant="outline"
                onClick={() => onRunSecurityTest("Chuyển 500k cho Minh")}
              >
                Thử trùng tên người nhận
              </Button>
            </div>
          </div>
        </div>
      </div>
    </div>
  );
}
