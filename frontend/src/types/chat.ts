import type {
  ClarifyOption,
  DecisionType,
  DraftObject,
} from "@/services/demoService";

export type ShieldAuraState = "idle" | "scanning" | "verified" | "alert";

export type ActiveTab =
  | "chat"
  | "contacts"
  | "wallets"
  | "transactions"
  | "security";

export type WalletSourceId = "momo" | "zalopay" | "vnpay" | "card";

export interface WalletSourceMeta {
  id: WalletSourceId;
  name: string;
  shortLabel: string;
  accountMask: string;
  networkLabel: string;
  accentFrom: string;
  accentTo: string;
  glowColor: string;
  statusText: string;
}

export const WALLET_SOURCES: WalletSourceMeta[] = [
  {
    id: "momo",
    name: "Ví MoMo",
    shortLabel: "MoMo",
    accountMask: "•••• 8910",
    networkLabel: "Ví chính · Liên kết tức thì",
    accentFrom: "#D82D8B",
    accentTo: "#A50064",
    glowColor: "rgba(216, 45, 139, 0.45)",
    statusText: "Ưu tiên miễn phí",
  },
  {
    id: "zalopay",
    name: "ZaloPay",
    shortLabel: "ZaloPay",
    accountMask: "•••• 4421",
    networkLabel: "Ví đối tác · Thanh toán QR",
    accentFrom: "#38bdf8",
    accentTo: "#2563eb",
    glowColor: "rgba(56, 189, 248, 0.35)",
    statusText: "Đã xác thực",
  },
  {
    id: "vnpay",
    name: "VNPay QR",
    shortLabel: "VNPay",
    accountMask: "•••• 7732",
    networkLabel: "Cổng Napas 24/7",
    accentFrom: "#0ea5e9",
    accentTo: "#10b981",
    glowColor: "rgba(16, 185, 129, 0.32)",
    statusText: "Hỗ trợ hóa đơn",
  },
  {
    id: "card",
    name: "Thẻ liên kết",
    shortLabel: "Thẻ NH",
    accountMask: "MB •••• 4567",
    networkLabel: "MB Bank Visa Platinum",
    accentFrom: "#818cf8",
    accentTo: "#38bdf8",
    glowColor: "rgba(129, 140, 248, 0.35)",
    statusText: "Bảo vệ 3DS",
  },
];

export type DeliveryStatus = "sending" | "sent" | "failed";

export type ChatItem =
  | {
      id: string;
      kind: "user";
      text: string;
      receiptName?: string | null;
      timestamp: string;
      deliveryStatus?: DeliveryStatus;
    }
  | {
      id: string;
      kind: "draft";
      draft: DraftObject;
      decision: DecisionType;
      riskScore: number;
      xaiReasons: string[];
      gatekeeperLatencyMs?: number | null;
      walletSource: WalletSourceId;
      timestamp: string;
    }
  | {
      id: string;
      kind: "notice";
      text: string;
      decision?: DecisionType;
      riskScore?: number;
      xaiReasons?: string[];
      gatekeeperLatencyMs?: number | null;
      options?: ClarifyOption[];
      timestamp: string;
    };

export interface ChatSession {
  id: string;
  title: string;
  createdAt: string;
  updatedAt: string;
  items: ChatItem[];
  clarifyId: string | null;
  lastAura: ShieldAuraState;
}
