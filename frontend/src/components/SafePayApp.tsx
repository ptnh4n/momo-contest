"use client";

import * as React from "react";
import { AnimatePresence, motion } from "framer-motion";
import { toast } from "sonner";
import { AgentChat } from "@/components/AgentChat";
import { AuthPinModal } from "@/components/AuthPinModal";
import { formatVnd } from "@/components/PaymentConfirmCard";
import { RightVaultPanel } from "@/components/RightVaultPanel";
import { SidebarDock } from "@/components/SidebarDock";
import { AccountModal } from "@/components/AccountModal";
import {
  ContactsView,
  SecurityShieldView,
  TransactionsView,
  WalletsView,
} from "@/components/WorkspaceViews";
import {
  cancelDraftTransaction,
  getBackendHealth,
  getWalletState,
  resetDemoAccount,
  sendChatMessage,
  type ChatApiResponse,
  type ClarifyOption,
  type ConfirmApiResponse,
  type ContactView,
  type DraftObject,
  type WalletStateResponse,
} from "@/services/demoService";
import {
  cancelSandboxDraft,
  confirmSandboxDraft,
  getSandboxWalletState,
  resetSandboxDemo,
  sendSandboxChatMessage,
} from "@/services/localSandbox";
import type {
  ActiveTab,
  ChatItem,
  ChatSession,
  ShieldAuraState,
  WalletSourceId,
} from "@/types/chat";

const MAX_RECEIPT_BYTES = 5 * 1024 * 1024;
const STORAGE_SESSIONS_KEY = "safepay_chat_sessions_v1";
const STORAGE_ACTIVE_KEY = "safepay_active_session_v1";

const DEFAULT_SESSION: ChatSession = {
  id: "session-default",
  title: "Cuộc trò chuyện mới",
  createdAt: "",
  updatedAt: "",
  items: [],
  clarifyId: null,
  lastAura: "idle",
};

function readReceipt(file: File): Promise<string> {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onload = () => resolve(String(reader.result).split(",", 2)[1]);
    reader.onerror = () => reject(new Error("Không đọc được ảnh hóa đơn."));
    reader.readAsDataURL(file);
  });
}

function makeSessionTitle(text: string): string {
  const clean = text.trim();
  return clean.length > 34 ? `${clean.slice(0, 34)}…` : clean;
}

export function SafePayApp() {
  const [sessions, setSessions] = React.useState<ChatSession[]>([DEFAULT_SESSION]);
  const [activeSessionId, setActiveSessionId] = React.useState<string>("session-default");
  const [storageHydrated, setStorageHydrated] = React.useState(false);

  const [activeTab, setActiveTab] = React.useState<ActiveTab>("chat");
  const [activeWallet, setActiveWallet] = React.useState<WalletSourceId>("momo");
  const [auraState, setAuraState] = React.useState<ShieldAuraState>("idle");
  const [shieldBoost, setShieldBoost] = React.useState(false);

  const [inputValue, setInputValue] = React.useState("");
  const [receipt, setReceipt] = React.useState<File | null>(null);

  const [walletState, setWalletState] = React.useState<WalletStateResponse | null>(null);
  const [isLoadingBalance, setIsLoadingBalance] = React.useState(true);
  const [backendReachable, setBackendReachable] = React.useState<boolean | null>(null);
  const [gatekeeperLoaded, setGatekeeperLoaded] = React.useState(false);
  const [isDemoOfflineMode, setIsDemoOfflineMode] = React.useState(false);

  const [isSending, setIsSending] = React.useState(false);
  const [isResetting, setIsResetting] = React.useState(false);
  const [cancellingTxId, setCancellingTxId] = React.useState<string | null>(null);
  const [activeDraft, setActiveDraft] = React.useState<DraftObject | null>(null);
  const [pinModalOpen, setPinModalOpen] = React.useState(false);
  const [accountModalOpen, setAccountModalOpen] = React.useState(false);
  const [mobileSidebarOpen, setMobileSidebarOpen] = React.useState(false);
  const [showRightVault, setShowRightVault] = React.useState(true);
  const [mobileVaultOpen, setMobileVaultOpen] = React.useState(false);

  const operation = React.useRef(false);
  const pending = React.useRef<{
    message: string;
    file?: File;
    option?: ClarifyOption;
    clarifyId: string | null;
    intentId: string;
  } | null>(null);

  const activeSession = React.useMemo(
    () => sessions.find((s) => s.id === activeSessionId) ?? sessions[0] ?? DEFAULT_SESSION,
    [sessions, activeSessionId]
  );

  const isBusy =
    isSending ||
    isResetting ||
    cancellingTxId !== null ||
    pinModalOpen ||
    isLoadingBalance;

  // Hydrate persisted chat history on client asynchronously to avoid cascading renders
  React.useEffect(() => {
    let active = true;
    Promise.resolve().then(() => {
      if (!active) return;
      try {
        const rawSessions = window.localStorage.getItem(STORAGE_SESSIONS_KEY);
        const rawActive = window.localStorage.getItem(STORAGE_ACTIVE_KEY);
        if (rawSessions) {
          const parsed = JSON.parse(rawSessions) as ChatSession[];
          if (Array.isArray(parsed) && parsed.length > 0) {
            setSessions(parsed);
            if (rawActive && parsed.some((s) => s.id === rawActive)) {
              setActiveSessionId(rawActive);
            } else {
              setActiveSessionId(parsed[0].id);
            }
          }
        } else {
          const nowIso = new Date().toISOString();
          setSessions([
            { ...DEFAULT_SESSION, createdAt: nowIso, updatedAt: nowIso },
          ]);
        }
      } catch {
        // Ignore storage parsing errors
      } finally {
        setStorageHydrated(true);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  React.useEffect(() => {
    if (!storageHydrated) return;
    try {
      window.localStorage.setItem(STORAGE_SESSIONS_KEY, JSON.stringify(sessions));
      window.localStorage.setItem(STORAGE_ACTIVE_KEY, activeSessionId);
    } catch {
      // Ignore quota errors
    }
  }, [sessions, activeSessionId, storageHydrated]);

  const loadWalletAndHealth = React.useCallback(async (offlineMode: boolean) => {
    if (offlineMode) {
      setWalletState(getSandboxWalletState());
      setBackendReachable(false);
      setGatekeeperLoaded(true);
      setIsLoadingBalance(false);
      return;
    }

    try {
      const [stateData, healthData] = await Promise.all([
        getWalletState(),
        getBackendHealth().catch(() => null),
      ]);
      setWalletState(stateData);
      setBackendReachable(true);
      setGatekeeperLoaded(Boolean(healthData?.gatekeeper_loaded));
    } catch {
      setBackendReachable(false);
      toast.error("Không tải được số dư ví demo.");
    } finally {
      setIsLoadingBalance(false);
    }
  }, []);

  React.useEffect(() => {
    let active = true;
    Promise.resolve().then(() => {
      if (active) {
        void loadWalletAndHealth(isDemoOfflineMode);
      }
    });
    return () => {
      active = false;
    };
  }, [isDemoOfflineMode, loadWalletAndHealth]);

  const updateSession = React.useCallback(
    (sessionId: string, updater: (prev: ChatSession) => ChatSession) => {
      setSessions((prev) =>
        prev.map((s) => (s.id === sessionId ? updater(s) : s))
      );
    },
    []
  );

  const handleNewChat = () => {
    if (isSending) return;
    const nowIso = new Date().toISOString();
    const newId = `chat-${crypto.randomUUID()}`;
    const newSession: ChatSession = {
      id: newId,
      title: "Cuộc trò chuyện mới",
      createdAt: nowIso,
      updatedAt: nowIso,
      items: [],
      clarifyId: null,
      lastAura: "idle",
    };
    setSessions((prev) => [newSession, ...prev]);
    setActiveSessionId(newId);
    setAuraState("idle");
    setInputValue("");
    setReceipt(null);
    pending.current = null;
  };

  const handleSelectSession = (sessionId: string) => {
    setActiveSessionId(sessionId);
    const target = sessions.find((s) => s.id === sessionId);
    setAuraState(target?.lastAura ?? "idle");
  };

  const handleDeleteSession = (sessionId: string) => {
    setSessions((prev) => {
      const remaining = prev.filter((s) => s.id !== sessionId);
      if (remaining.length === 0) {
        const nowIso = new Date().toISOString();
        const fresh: ChatSession = {
          id: `chat-${crypto.randomUUID()}`,
          title: "Cuộc trò chuyện mới",
          createdAt: nowIso,
          updatedAt: nowIso,
          items: [],
          clarifyId: null,
          lastAura: "idle",
        };
        setActiveSessionId(fresh.id);
        setAuraState("idle");
        return [fresh];
      }
      if (sessionId === activeSessionId) {
        setActiveSessionId(remaining[0].id);
        setAuraState(remaining[0].lastAura);
      }
      return remaining;
    });
  };

  const handleSend = async (
    rawText: string,
    file?: File,
    option?: ClarifyOption
  ) => {
    const message = rawText.trim();
    if (!message || isBusy || operation.current) return;
    if (option && !activeSession.clarifyId) return;

    const targetSessionId = activeSession.id;
    const currentClarifyId = activeSession.clarifyId;

    operation.current = true;
    setIsSending(true);
    setAuraState("scanning");

    const attempt = pending.current;
    const intentId =
      attempt &&
      attempt.message === message &&
      attempt.file === file &&
      attempt.option === option &&
      attempt.clarifyId === currentClarifyId
        ? attempt.intentId
        : crypto.randomUUID();

    pending.current = {
      message,
      file,
      option,
      clarifyId: currentClarifyId,
      intentId,
    };

    try {
      const imageBase64 = file ? await readReceipt(file) : undefined;
      const chatArgs = {
        imageBase64,
        conversationId: targetSessionId,
        clarifyChoice:
          option && currentClarifyId
            ? {
                ref_intent_id: currentClarifyId,
                contact_id: option.contact_id ?? undefined,
                amount: option.amount ?? undefined,
              }
            : undefined,
      };

      const res: ChatApiResponse = isDemoOfflineMode
        ? await sendSandboxChatMessage(message, intentId, chatArgs)
        : await sendChatMessage(message, intentId, chatArgs);

      pending.current = null;
      const nowIso = new Date().toISOString();

      let nextAura: ShieldAuraState = "idle";
      if (res.decision === "BLOCK_ANOMALY") {
        nextAura = "alert";
      } else if (
        res.decision === "PASS_AUTO" ||
        res.draft?.status === "COMPLETED"
      ) {
        nextAura = "verified";
      }

      updateSession(targetSessionId, (prev) => {
        const nextItems: ChatItem[] = [
          ...prev.items,
          {
            id: `user-${intentId}`,
            kind: "user",
            text: message,
            receiptName: file?.name ?? null,
            timestamp: nowIso,
          },
        ];

        if (res.draft) {
          nextItems.push({
            id: intentId,
            kind: "draft",
            draft: res.draft,
            decision: res.decision,
            riskScore: res.risk_score,
            xaiReasons: res.xai_reasons ?? [],
            walletSource: activeWallet,
            timestamp: nowIso,
          });
        } else if (res.decision === "CLARIFY") {
          nextItems.push({
            id: intentId,
            kind: "notice",
            decision: "CLARIFY",
            riskScore: res.risk_score,
            xaiReasons: res.xai_reasons ?? [],
            text:
              res.reply_text?.trim() ||
              (res.clarify_options?.kind === "CONTACT"
                ? "Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người nhận bên dưới:"
                : res.clarify_options?.kind === "CURRENCY_UNIT"
                  ? "Số tiền chưa rõ đơn vị. Vui lòng xác nhận chính xác số tiền:"
                  : "Cần làm rõ thông tin giao dịch. Hãy nhập thêm chi tiết."),
            options: res.clarify_options?.options,
            timestamp: nowIso,
          });
        } else if (res.decision === "BLOCK_ANOMALY") {
          nextItems.push({
            id: intentId,
            kind: "notice",
            decision: "BLOCK_ANOMALY",
            riskScore: res.risk_score,
            xaiReasons: res.xai_reasons ?? [],
            text:
              res.reply_text ||
              "Lá chắn AI đã chặn giao dịch này do phát hiện dấu hiệu rủi ro cao.",
            timestamp: nowIso,
          });
        } else if (res.reply_text) {
          nextItems.push({
            id: intentId,
            kind: "notice",
            decision: res.decision,
            riskScore: res.risk_score,
            xaiReasons: res.xai_reasons ?? [],
            text: res.reply_text,
            timestamp: nowIso,
          });
        }

        const isFirstTurn = prev.items.length === 0;
        return {
          ...prev,
          title: isFirstTurn ? makeSessionTitle(message) : prev.title,
          createdAt: prev.createdAt || nowIso,
          updatedAt: nowIso,
          items: nextItems,
          clarifyId: res.clarify_options?.options.length ? intentId : null,
          lastAura: nextAura,
        };
      });

      setAuraState(nextAura);
      if (res.new_balance != null) {
        setWalletState((prev) =>
          prev ? { ...prev, balance: res.new_balance! } : prev
        );
      }

      if (res.decision === "PASS_AUTO" || res.draft?.status === "COMPLETED") {
        setShieldBoost(true);
        window.setTimeout(() => setShieldBoost(false), 1600);
        void loadWalletAndHealth(isDemoOfflineMode);
      }

      if (!option) setInputValue("");
      if (file) setReceipt(null);
    } catch (err) {
      setAuraState("idle");
      toast.error(
        err instanceof Error ? err.message : "Không thể gửi yêu cầu"
      );
    } finally {
      operation.current = false;
      setIsSending(false);
    }
  };

  const handleReceiptSelection = (
    event: React.ChangeEvent<HTMLInputElement>
  ) => {
    const file = event.target.files?.[0];
    event.target.value = "";
    if (!file) return;
    if (
      !["image/png", "image/jpeg", "image/webp"].includes(file.type) ||
      file.size > MAX_RECEIPT_BYTES
    ) {
      toast.error("Dùng ảnh PNG, JPEG hoặc WebP tối đa 5 MB.");
      return;
    }
    setReceipt(file);
  };

  const handleOpenConfirm = (draft: DraftObject) => {
    if (isBusy || operation.current) return;
    setActiveDraft(draft);
    setPinModalOpen(true);
  };

  const handleConfirmSuccess = (res: ConfirmApiResponse) => {
    setAuraState("verified");
    setShieldBoost(true);
    window.setTimeout(() => setShieldBoost(false), 1800);

    setWalletState((prev) =>
      prev ? { ...prev, balance: res.new_balance } : prev
    );

    updateSession(activeSession.id, (prev) => ({
      ...prev,
      updatedAt: new Date().toISOString(),
      lastAura: "verified",
      items: prev.items.map((item) =>
        item.kind === "draft" && item.draft.tx_id === res.tx_id
          ? { ...item, draft: { ...item.draft, status: "COMPLETED" } }
          : item
      ),
    }));

    void loadWalletAndHealth(isDemoOfflineMode);
  };

  const handleCancelDraft = async (draft: DraftObject) => {
    if (isBusy || operation.current) return;
    operation.current = true;
    setCancellingTxId(draft.tx_id);
    try {
      const res = isDemoOfflineMode
        ? await cancelSandboxDraft(draft.tx_id)
        : await cancelDraftTransaction(draft.tx_id);
      updateSession(activeSession.id, (prev) => ({
        ...prev,
        updatedAt: new Date().toISOString(),
        lastAura: "idle",
        items: prev.items.map((item) =>
          item.kind === "draft" && item.draft.tx_id === res.tx_id
            ? { ...item, draft: { ...item.draft, status: "CANCELLED" } }
            : item
        ),
      }));
      setAuraState("idle");
      toast.info("Đã hủy bản nháp giao dịch.");
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Không thể hủy giao dịch";
      toast.error(msg);
    } finally {
      operation.current = false;
      setCancellingTxId(null);
    }
  };

  const handleResetDemo = async () => {
    if (isBusy || operation.current) return;
    operation.current = true;
    setIsResetting(true);
    try {
      const res = isDemoOfflineMode
        ? resetSandboxDemo()
        : await resetDemoAccount();
      pending.current = null;
      const nowIso = new Date().toISOString();
      const freshSession: ChatSession = {
        id: `chat-${crypto.randomUUID()}`,
        title: "Cuộc trò chuyện mới",
        createdAt: nowIso,
        updatedAt: nowIso,
        items: [],
        clarifyId: null,
        lastAura: "idle",
      };
      setSessions([freshSession]);
      setActiveSessionId(freshSession.id);
      setInputValue("");
      setReceipt(null);
      setActiveDraft(null);
      setPinModalOpen(false);
      setAuraState("idle");
      await loadWalletAndHealth(isDemoOfflineMode);
      toast.success(`Đã reset tài khoản Demo (${formatVnd(res.balance)})`);
    } catch (err) {
      const msg =
        err instanceof Error ? err.message : "Reset tài khoản Demo thất bại";
      toast.error(msg);
    } finally {
      operation.current = false;
      setIsResetting(false);
    }
  };

  const handleToggleOfflineMode = (enabled: boolean) => {
    setIsDemoOfflineMode(enabled);
    toast.info(
      enabled
        ? "Đã chuyển sang Chế độ Mô phỏng Demo (Sandbox nội bộ)."
        : "Đã chuyển sang kết nối Live Backend."
    );
  };

  const handleQuickTransferContact = (contact: ContactView) => {
    const alias = contact.aliases[0] ?? contact.full_name;
    setActiveTab("chat");
    setInputValue(`Chuyển 200k cho ${alias}`);
  };

  const handleRunSecurityTest = (prompt: string) => {
    setActiveTab("chat");
    void handleSend(prompt);
  };

  const balance = walletState?.balance ?? null;
  const dailyTransferred = walletState?.daily_transferred ?? 0;
  const autoApproveLimit = walletState?.auto_approve_limit ?? 100_000;
  const contacts = walletState?.contacts ?? [];
  const recentTransactions = walletState?.recent_transactions ?? [];

  return (
    <div className="obsidian-canvas relative flex h-[100dvh] w-full overflow-hidden">
      {/* Subtle ambient volumetric aurora */}
      <div
        aria-hidden="true"
        className="pointer-events-none fixed inset-0 overflow-hidden"
      >
        <div className="aurora-blob-1 absolute -left-28 -top-28 size-[420px] rounded-full bg-[#D82D8B]/12 blur-[120px]" />
        <div className="aurora-blob-2 absolute -right-28 top-1/4 size-[460px] rounded-full bg-[#A50064]/14 blur-[130px]" />
        <div className="aurora-blob-3 absolute bottom-[-160px] left-1/3 size-[420px] rounded-full bg-pink-400/[0.07] blur-[130px]" />
      </div>

      {/* Seamless 3-Column Web Workspace */}
      <div className="relative z-10 flex h-full min-h-0 w-full">
        {/* Left Navigation & History Rail (Desktop) */}
        <div className="hidden h-full w-[268px] shrink-0 border-r border-white/[0.07] lg:block">
          <SidebarDock
            activeTab={activeTab}
            onSelectTab={setActiveTab}
            sessions={sessions}
            activeSessionId={activeSession.id}
            onSelectSession={handleSelectSession}
            onNewChat={handleNewChat}
            onDeleteSession={handleDeleteSession}
            onOpenAccount={() => setAccountModalOpen(true)}
            contactsCount={contacts.length}
            transactionsCount={recentTransactions.length}
            auraState={auraState}
            isDemoOfflineMode={isDemoOfflineMode}
            backendReachable={backendReachable}
          />
        </div>

        {/* Center Stage */}
        <div className="flex min-w-0 flex-1 flex-col min-h-0">
          {activeTab === "chat" && (
            <AgentChat
              session={activeSession}
              balance={balance}
              activeWallet={activeWallet}
              auraState={auraState}
              shieldBoost={shieldBoost}
              onConfirmHoverChange={setShieldBoost}
              inputValue={inputValue}
              onInputChange={setInputValue}
              receipt={receipt}
              onReceiptSelect={handleReceiptSelection}
              onClearReceipt={() => setReceipt(null)}
              onSend={(text, file, opt) => void handleSend(text, file, opt)}
              onOpenConfirm={handleOpenConfirm}
              onCancelDraft={(d) => void handleCancelDraft(d)}
              onResetDemo={() => void handleResetDemo()}
              isBusy={isBusy}
              isSending={isSending}
              isResetting={isResetting}
              cancellingTxId={cancellingTxId}
              backendReachable={backendReachable}
              isDemoOfflineMode={isDemoOfflineMode}
              onRetryBackend={() => void loadWalletAndHealth(false)}
              onEnableDemoOffline={() => handleToggleOfflineMode(true)}
              onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
              onToggleRightVault={() => {
                if (window.innerWidth >= 1280) {
                  setShowRightVault((prev) => !prev);
                } else {
                  setMobileVaultOpen((prev) => !prev);
                }
              }}
              showRightVault={showRightVault}
            />
          )}

          {activeTab === "contacts" && (
            <ContactsView
              contacts={contacts}
              onQuickTransfer={handleQuickTransferContact}
              onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            />
          )}

          {activeTab === "wallets" && (
            <WalletsView
              balance={balance}
              dailyTransferred={dailyTransferred}
              autoApproveLimit={autoApproveLimit}
              activeWallet={activeWallet}
              onWalletChange={setActiveWallet}
              auraState={auraState}
              onResetDemo={() => void handleResetDemo()}
              isResetting={isResetting}
              onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            />
          )}

          {activeTab === "transactions" && (
            <TransactionsView
              transactions={recentTransactions}
              dailyTransferred={dailyTransferred}
              onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            />
          )}

          {activeTab === "security" && (
            <SecurityShieldView
              auraState={auraState}
              onPreviewAura={setAuraState}
              onRunSecurityTest={handleRunSecurityTest}
              onOpenMobileSidebar={() => setMobileSidebarOpen(true)}
            />
          )}
        </div>

        {/* Right Smart Vault & Shield Rail (Desktop xl+) */}
        {showRightVault && (
          <div className="hidden h-full w-[332px] shrink-0 border-l border-white/[0.07] xl:block">
            <RightVaultPanel
              balance={balance}
              dailyTransferred={dailyTransferred}
              autoApproveLimit={autoApproveLimit}
              recentTransactions={recentTransactions}
              activeWallet={activeWallet}
              onWalletChange={setActiveWallet}
              auraState={auraState}
              gatekeeperLoaded={gatekeeperLoaded}
              isLoading={isLoadingBalance}
              onViewAllTransactions={() => setActiveTab("transactions")}
            />
          </div>
        )}
      </div>

      {/* Mobile Left Sidebar Drawer */}
      <AnimatePresence>
        {mobileSidebarOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-40 flex bg-black/65 backdrop-blur-sm lg:hidden"
            onClick={() => setMobileSidebarOpen(false)}
          >
            <motion.div
              initial={{ x: -300 }}
              animate={{ x: 0 }}
              exit={{ x: -300 }}
              transition={{ type: "spring", stiffness: 360, damping: 30 }}
              className="h-full w-[290px]"
              onClick={(e) => e.stopPropagation()}
            >
              <SidebarDock
                activeTab={activeTab}
                onSelectTab={setActiveTab}
                sessions={sessions}
                activeSessionId={activeSession.id}
                onSelectSession={handleSelectSession}
                onNewChat={handleNewChat}
                onDeleteSession={handleDeleteSession}
                onOpenAccount={() => setAccountModalOpen(true)}
                contactsCount={contacts.length}
                transactionsCount={recentTransactions.length}
                auraState={auraState}
                isDemoOfflineMode={isDemoOfflineMode}
                backendReachable={backendReachable}
                isMobileDrawer
                onCloseMobile={() => setMobileSidebarOpen(false)}
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Tablet / Mobile Right Vault Slide-over Drawer (< xl) */}
      <AnimatePresence>
        {mobileVaultOpen && (
          <motion.div
            initial={{ opacity: 0 }}
            animate={{ opacity: 1 }}
            exit={{ opacity: 0 }}
            className="fixed inset-0 z-40 flex justify-end bg-black/65 backdrop-blur-sm xl:hidden"
            onClick={() => setMobileVaultOpen(false)}
          >
            <motion.div
              initial={{ x: 340 }}
              animate={{ x: 0 }}
              exit={{ x: 340 }}
              transition={{ type: "spring", stiffness: 360, damping: 30 }}
              className="h-full w-[332px] max-w-[92vw] border-l border-white/[0.08]"
              onClick={(e) => e.stopPropagation()}
            >
              <RightVaultPanel
                balance={balance}
                dailyTransferred={dailyTransferred}
                autoApproveLimit={autoApproveLimit}
                recentTransactions={recentTransactions}
                activeWallet={activeWallet}
                onWalletChange={setActiveWallet}
                auraState={auraState}
                gatekeeperLoaded={gatekeeperLoaded}
                isLoading={isLoadingBalance}
                onViewAllTransactions={() => {
                  setActiveTab("transactions");
                  setMobileVaultOpen(false);
                }}
              />
            </motion.div>
          </motion.div>
        )}
      </AnimatePresence>

      {/* Modals */}
      <AuthPinModal
        open={pinModalOpen}
        onOpenChange={setPinModalOpen}
        draft={activeDraft}
        onConfirmSuccess={handleConfirmSuccess}
        onConfirmExecute={
          isDemoOfflineMode
            ? (txId, pinCode, saveAlias) =>
                confirmSandboxDraft(txId, pinCode, saveAlias)
            : undefined
        }
      />

      <AccountModal
        open={accountModalOpen}
        onOpenChange={setAccountModalOpen}
        balance={balance}
        dailyTransferred={dailyTransferred}
        autoApproveLimit={autoApproveLimit}
        isDemoOfflineMode={isDemoOfflineMode}
        onToggleDemoOfflineMode={handleToggleOfflineMode}
        backendReachable={backendReachable}
        onResetDemo={handleResetDemo}
        isResetting={isResetting}
      />
    </div>
  );
}
