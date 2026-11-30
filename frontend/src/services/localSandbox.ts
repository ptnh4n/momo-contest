import type {
  ChatApiResponse,
  ConfirmApiResponse,
  ContactView,
  DraftObject,
  TransactionView,
  WalletStateResponse,
} from "@/services/demoService";

interface PendingSlot {
  amount?: number;
  contactQuery?: string;
  contactId?: string;
  rawAcct?: string;
  bankCode?: string;
  sourceType: DraftObject["source_type"];
  note: string;
}

interface SandboxState {
  balance: number;
  daily_transferred: number;
  auto_approve_limit: number;
  contacts: ContactView[];
  recent_transactions: TransactionView[];
  drafts: Map<string, DraftObject>;
  intentResponses: Map<string, ChatApiResponse>;
  clarifyStore: Map<
    string,
    {
      amount?: number;
      contactQuery?: string;
      contactId?: string;
      rawAcct?: string;
      bankCode?: string;
      sourceType: DraftObject["source_type"];
      note: string;
    }
  >;
  pendingSlots: Map<string, PendingSlot>;
}

const DEMO_PIN = "123456";
const SCAM_BLACKLIST = new Map<string, string>([
  ["0000000001", "Tài khoản giả danh cơ quan công an (Cảnh báo cộng đồng)"],
  ["0000000002", "Tài khoản giả danh shipper thu hộ lừa đảo"],
  ["0000000003", "Tài khoản nghi vấn rửa tiền / chiếm đoạt tài sản"],
]);

function createSeedContacts(): ContactView[] {
  return [
    {
      contact_id: "C_001",
      full_name: "Nguyễn Văn Nam",
      bank_code: "MB",
      account_number: "9001234567",
      trust_level: "TRUSTED",
      aliases: ["thằng Nam", "Nam"],
    },
    {
      contact_id: "C_002",
      full_name: "Trần Quốc Hùng",
      bank_code: "VCB",
      account_number: "9007654321",
      trust_level: "TRUSTED",
      aliases: ["sếp", "sếp Hùng"],
    },
    {
      contact_id: "C_003",
      full_name: "Lê Quang Minh",
      bank_code: "TCB",
      account_number: "9001112222",
      trust_level: "NEW",
      aliases: ["Minh"],
    },
    {
      contact_id: "C_004",
      full_name: "Phạm Thanh Minh",
      bank_code: "ACB",
      account_number: "9003334444",
      trust_level: "NEW",
      aliases: ["Minh"],
    },
  ];
}

function createSeedTransactions(): TransactionView[] {
  return [
    {
      tx_id: "tx_seed_001",
      recipient_name: "Nguyễn Văn Nam",
      bank_code: "MB",
      amount: 200000,
      note: "Cà phê sáng nhóm dự án",
      completed_at: "Hôm nay · 09:15",
    },
  ];
}

function createInitialState(): SandboxState {
  return {
    balance: 10_000_000,
    daily_transferred: 200_000,
    auto_approve_limit: 100_000,
    contacts: createSeedContacts(),
    recent_transactions: createSeedTransactions(),
    drafts: new Map(),
    intentResponses: new Map(),
    clarifyStore: new Map(),
    pendingSlots: new Map(),
  };
}

let state: SandboxState = createInitialState();

function normalizeVi(input: string): string {
  return input
    .toLowerCase()
    .replace(/đ/g, "d")
    .normalize("NFD")
    .replace(/[\u0300-\u036f]/g, "")
    .trim();
}

function maskAccount(acct: string): string {
  return acct.length <= 4 ? acct : `****${acct.slice(-3)}`;
}

function stripNonMoneyCounts(text: string): string {
  return text
    .replace(/\b(?:thang|ngay|nam|ban|lan|muc|quan|phong|tang|lop|nhom|top|ma|so)\s+\d{1,4}\b/gi, " ")
    .replace(/\b\d{1,4}\s*(?:nguoi|ban|dua|phut|gio|ngay|thang|tuan|nam|mon|ly|coc|phan|suat|%)\b/gi, " ")
    .replace(/\s+/g, " ")
    .trim();
}

function extractAmount(message: string): {
  status: "OK" | "AMBIGUOUS" | "INVALID" | "NOT_FOUND";
  amount?: number;
  bareNumber?: number;
} {
  const clean = stripNonMoneyCounts(normalizeVi(message)).replace(/\b\d{8,16}\b/g, " ");
  if (/(?<!\w)-\s*\d+(?:[.,]\d+)?\s*(?:tr(?:ieu)?|k|nghin|ngan|vnd|d)?\b/i.test(clean)) {
    return { status: "INVALID" };
  }

  const sh = clean.match(/(\d+)\s*(?:tr|trieu)\s*(\d{1,3})\b/i);
  if (sh) {
    const whole = Number(sh[1]);
    const frac = Number(sh[2]) * 10 ** (6 - sh[2].length);
    const val = whole * 1_000_000 + frac;
    return val > 0 ? { status: "OK", amount: val } : { status: "INVALID" };
  }

  const mil = clean.match(/(\d+(?:[.,]\d+)?)\s*(?:tr|trieu)\b/i);
  if (mil) {
    const val = Math.round(Number(mil[1].replace(",", ".")) * 1_000_000);
    return val > 0 ? { status: "OK", amount: val } : { status: "INVALID" };
  }

  const tho = clean.match(/(\d+(?:[.,]\d+)?)\s*(?:k|nghin|ngan)\b/i);
  if (tho) {
    const val = Math.round(Number(tho[1].replace(",", ".")) * 1_000);
    return val > 0 ? { status: "OK", amount: val } : { status: "INVALID" };
  }

  const vnd = clean.match(/(\d{1,3}(?:[.,]\d{3})+|\d+)\s*(?:vnd|dong|d)\b/i);
  if (vnd) {
    const val = Number(vnd[1].replace(/[.,]/g, ""));
    return val > 0 ? { status: "OK", amount: val } : { status: "INVALID" };
  }

  const formatted = clean.match(/\b(\d{1,3}(?:\.\d{3})+|\d{1,3}(?:,\d{3})+)\b/);
  if (formatted) {
    const val = Number(formatted[1].replace(/[.,]/g, ""));
    return val > 0 ? { status: "OK", amount: val } : { status: "INVALID" };
  }

  const bare = clean.match(/\b(\d{1,7})\b/);
  if (bare) {
    const n = Number(bare[1]);
    if (n <= 0) {
      return { status: "INVALID" };
    }
    if (n <= 9_999) {
      return { status: "AMBIGUOUS", bareNumber: n };
    }
    return { status: "OK", amount: n };
  }

  return { status: "NOT_FOUND" };
}

function findMatchingContacts(query: string): ContactView[] {
  const q = normalizeVi(query);
  if (!q) return [];
  return state.contacts.filter((c) => {
    const full = normalizeVi(c.full_name);
    if (q.includes(full) || (q.length >= 3 && full.includes(q))) return true;
    return c.aliases.some((alias) => {
      const na = normalizeVi(alias);
      return q.includes(na) || (q.length >= 3 && na.includes(q));
    });
  });
}

function getConversationalReply(norm: string): string | null {
  if (/^(?:xin\s+chao|chao(?:\s+(?:ban|bot|ai|em|anh|chi|ad|safepay|momo))?|hello|hi+|hey+|alo+)\b/.test(norm)) {
    return (
      "Xin chào! Mình là SafePay Agent — trợ lý thanh toán ví MoMo thông minh. " +
      "Mình có thể giúp bạn chuyển tiền theo tên/biệt danh hoặc STK, chia hóa đơn từ ảnh, " +
      "và kiểm tra cảnh báo lừa đảo. Bạn muốn mình hỗ trợ gì hôm nay ạ?"
    );
  }
  if (/^(?:cam\s+on|thank(?:\s*you|s)?|tks|ty)\b/.test(norm)) {
    return "Không có chi ạ! Nếu bạn cần chuyển tiền, kiểm tra STK hay chia hóa đơn thì cứ nhắn mình nhé.";
  }
  if (/^(?:tam\s+biet|bye+|see\s+ya)\b/.test(norm)) {
    return "Tạm biệt bạn! Khi nào cần giao dịch an toàn, cứ gọi SafePay Agent nhé.";
  }
  if (/\b(?:ban\s+la\s+ai|ban\s+lam\s+duoc\s+gi|lam\s+duoc\s+gi|huong\s+dan|tro\s+giup|tinh\s+nang|bao\s+mat|help)\b/.test(norm)) {
    return (
      "Mình là SafePay Agent! Mình có thể hỗ trợ bạn:\n" +
      "• Chuyển tiền tự nhiên theo biệt danh (VD: 'Chuyển 500k cho thằng Nam') hoặc STK.\n" +
      "• Tải ảnh hóa đơn để OCR tự động đọc và chia tiền nhóm.\n" +
      "• Kiểm tra cảnh báo lừa đảo và bảo vệ 100% thông tin cá nhân (Zero-PII).\n" +
      "Bạn muốn thử lệnh nào ngay bây giờ ạ?"
    );
  }
  return null;
}

function nextTxId(): string {
  return `tx_sim_${Math.random().toString(36).slice(2, 10)}`;
}

export function getSandboxWalletState(): WalletStateResponse {
  return {
    balance: state.balance,
    daily_transferred: state.daily_transferred,
    auto_approve_limit: state.auto_approve_limit,
    contacts: state.contacts.map((c) => ({ ...c, aliases: [...c.aliases] })),
    recent_transactions: [...state.recent_transactions],
  };
}

export function resetSandboxDemo(): { status: "RESET_OK"; balance: number } {
  state = createInitialState();
  return { status: "RESET_OK", balance: state.balance };
}

export async function sendSandboxChatMessage(
  message: string,
  intentId: string,
  options?: {
    imageBase64?: string;
    conversationId?: string;
    clarifyChoice?: {
      ref_intent_id: string;
      contact_id?: string;
      amount?: number;
    };
  }
): Promise<ChatApiResponse> {
  await new Promise((resolve) => setTimeout(resolve, 680));

  const existing = state.intentResponses.get(intentId);
  if (existing) {
    return existing;
  }

  const convKey = options?.conversationId ?? "default";
  const norm = normalizeVi(message);
  const rawAcctMatch = message.match(/\b\d{8,16}\b/);
  const prior = options?.clarifyChoice?.ref_intent_id
    ? state.clarifyStore.get(options.clarifyChoice.ref_intent_id)
    : undefined;
  const slot =
    !options?.imageBase64 && !options?.clarifyChoice && !prior
      ? state.pendingSlots.get(convKey)
      : undefined;

  if (options?.clarifyChoice?.ref_intent_id) {
    state.clarifyStore.delete(options.clarifyChoice.ref_intent_id);
  }

  // Kịch bản hóa đơn điện hoặc chia tiền ăn nhóm nhanh
  if (
    !options?.clarifyChoice &&
    !options?.imageBase64 &&
    (norm.includes("hoa don dien") || norm.includes("tien dien"))
  ) {
    const txId = nextTxId();
    const draft: DraftObject = {
      tx_id: txId,
      recipient_name: "Tổng Công ty Điện lực EVN HCMC",
      recipient_account: "9900887766",
      bank_code: "VCB",
      amount: 485_000,
      note: "Thanh toán hóa đơn điện tháng 11",
      source_type: "CHAT_RAW_ACCT",
      suggested_alias: null,
      status: "DRAFT",
    };
    state.drafts.set(txId, draft);
    const res: ChatApiResponse = {
      reply_text: "Đã khởi tạo lệnh thanh toán hóa đơn điện an toàn.",
      decision: "REQUIRE_HITL",
      risk_score: 0.04,
      xai_reasons: [
        "Đã kiểm tra danh sách đen: Không phát hiện rủi ro",
        "Đơn vị cung cấp điện lực EVN đã xác thực",
      ],
      draft,
    };
    state.intentResponses.set(intentId, res);
    return res;
  }

  if (
    !options?.clarifyChoice &&
    (norm.includes("kiem tra giao dich dang ngo") ||
      norm.includes("lua dao") ||
      (rawAcctMatch && SCAM_BLACKLIST.has(rawAcctMatch[0])))
  ) {
    const acct = rawAcctMatch?.[0] ?? "0000000001";
    const scamReason =
      SCAM_BLACKLIST.get(acct) ||
      "Phát hiện dấu hiệu lừa đảo tâm lý & tài khoản nằm trong danh sách cảnh báo.";
    const txId = nextTxId();
    const blockedDraft: DraftObject = {
      tx_id: txId,
      recipient_name: "Tài khoản cảnh báo rủi ro cao",
      recipient_account: acct,
      bank_code: "MB",
      amount: 2_000_000,
      note: message,
      source_type: "CHAT_RAW_ACCT",
      suggested_alias: null,
      status: "BLOCKED",
    };
    state.drafts.set(txId, blockedDraft);
    const res: ChatApiResponse = {
      reply_text: "Lá chắn AI đã chặn giao dịch có dấu hiệu lừa đảo.",
      decision: "BLOCK_ANOMALY",
      risk_score: 0.96,
      xai_reasons: [
        `Hard Veto Blacklist: STK ${acct} trùng khớp cảnh báo (${scamReason})`,
        "Gatekeeper Multimodal phát hiện rủi ro bất thường cực cao (96%)",
      ],
      draft: blockedDraft,
    };
    state.intentResponses.set(intentId, res);
    return res;
  }

  if (options?.imageBase64) {
    const splitMatch = message.match(/(\d+)\s*người/i);
    const people = splitMatch ? Math.max(1, Number(splitMatch[1])) : 4;
    const perPerson = Math.round(400_000 / people);
    const contact =
      findMatchingContacts(message)[0] ?? state.contacts[0];
    const txId = nextTxId();
    const draft: DraftObject = {
      tx_id: txId,
      recipient_name: contact.full_name,
      recipient_account: contact.account_number,
      bank_code: contact.bank_code,
      amount: perPerson,
      note: `Chia hóa đơn OCR ${people} người`,
      source_type: "OCR_RECEIPT",
      suggested_alias: null,
      status: "DRAFT",
    };
    state.drafts.set(txId, draft);
    const res: ChatApiResponse = {
      reply_text: "Đã trích xuất hóa đơn OCR và áp dụng khóa HITL bắt buộc.",
      decision: "REQUIRE_HITL",
      risk_score: 0.18,
      xai_reasons: [
        "OCR_ALWAYS_HITL: Giao dịch từ ảnh hóa đơn bắt buộc xác thực PIN/Sinh trắc học",
        "NO_OCR_ALIAS: Khóa không lưu biệt danh từ dữ liệu OCR",
      ],
      draft,
    };
    state.intentResponses.set(intentId, res);
    return res;
  }

  // Xử lý số tiền & ghép ngữ cảnh hội thoại nhiều lượt
  let amount = options?.clarifyChoice?.amount ?? prior?.amount;
  let effectiveContactId = options?.clarifyChoice?.contact_id ?? prior?.contactId;
  let effectiveRawAcct = rawAcctMatch?.[0] ?? prior?.rawAcct;
  let effectiveContactQuery = prior?.contactQuery;
  let effectiveNote = prior?.note ?? message;

  if (amount == null && options?.clarifyChoice?.contact_id) {
    const selected = state.contacts.find(
      (c) => c.contact_id === options.clarifyChoice?.contact_id
    );
    state.pendingSlots.set(convKey, {
      contactId: options.clarifyChoice.contact_id,
      contactQuery: prior?.contactQuery,
      bankCode: selected?.bank_code,
      sourceType: "CHAT_CONTACT",
      note: prior?.note ?? message,
    });
    return {
      reply_text: selected
        ? `Mình đã ghi nhận người nhận ${selected.full_name} (${selected.bank_code} ${maskAccount(selected.account_number)}). Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500 nghìn)`
        : "Mình đã ghi nhận người nhận. Bạn muốn chuyển bao nhiêu tiền ạ?",
      decision: "CLARIFY",
      risk_score: 0.0,
      xai_reasons: [],
      draft: null,
      clarify_options: null,
    };
  }

  if (amount == null) {
    if (norm.includes("chia tien an nhom")) {
      amount = 350_000;
    } else {
      const parsed = extractAmount(message);
      if (parsed.status === "INVALID") {
        return {
          reply_text: "Số tiền giao dịch phải lớn hơn 0 VNĐ. Bạn vui lòng nhập lại số tiền hợp lệ nhé!",
          decision: "CLARIFY",
          risk_score: 0.0,
          xai_reasons: [],
          draft: null,
          clarify_options: null,
        };
      }

      const inlineMatches = !rawAcctMatch ? findMatchingContacts(message) : [];
      if (
        slot &&
        (parsed.status === "OK" || parsed.status === "AMBIGUOUS") &&
        !rawAcctMatch &&
        inlineMatches.length === 0 &&
        (slot.contactId || slot.rawAcct || slot.contactQuery)
      ) {
        state.pendingSlots.delete(convKey);
        effectiveContactId = slot.contactId;
        effectiveRawAcct = slot.rawAcct;
        effectiveContactQuery = slot.contactQuery;
        effectiveNote = slot.note;
      } else if (
        (parsed.status === "OK" || parsed.status === "AMBIGUOUS") &&
        (rawAcctMatch || inlineMatches.length > 0)
      ) {
        state.pendingSlots.delete(convKey);
      }

      if (parsed.status === "AMBIGUOUS" && parsed.bareNumber) {
        state.clarifyStore.set(intentId, {
          contactQuery: effectiveContactQuery ?? message,
          contactId: effectiveContactId,
          rawAcct: effectiveRawAcct,
          sourceType: effectiveRawAcct ? "CHAT_RAW_ACCT" : "CHAT_CONTACT",
          note: effectiveNote,
        });
        return {
          reply_text: "Vui lòng xác nhận đơn vị tiền tệ chính xác.",
          decision: "CLARIFY",
          risk_score: 0.0,
          xai_reasons: [
            "Currency Parser: Số tiền chưa kèm đơn vị rõ ràng (k / nghìn / triệu / VNĐ)",
          ],
          draft: null,
          clarify_options: {
            kind: "CURRENCY_UNIT",
            options: [
              {
                label: `${new Intl.NumberFormat("vi-VN").format(parsed.bareNumber * 1000)} VNĐ`,
                amount: parsed.bareNumber * 1000,
              },
              {
                label: `${new Intl.NumberFormat("vi-VN").format(parsed.bareNumber)} VNĐ`,
                amount: parsed.bareNumber,
              },
            ],
          },
        };
      }

      if (parsed.status === "NOT_FOUND" || !parsed.amount) {
        const convoReply = getConversationalReply(norm);
        if (slot?.amount != null && !convoReply) {
          state.pendingSlots.delete(convKey);
          amount = slot.amount;
          effectiveNote = `${slot.note} (${message})`;
          effectiveContactQuery = message;
        } else {
          if (convoReply) {
            state.pendingSlots.delete(convKey);
            return {
              reply_text: convoReply,
              decision: "CLARIFY",
              risk_score: 0.0,
              xai_reasons: [],
              draft: null,
              clarify_options: null,
            };
          }

          const hasTransferVerb = /\b(?:chuyen|ck|gui|ban|tra|nop|dong|thanh\s*toan)\b/.test(norm);
          if (!hasTransferVerb && !rawAcctMatch && inlineMatches.length === 0) {
            state.pendingSlots.delete(convKey);
            return {
              reply_text:
                "Mình là SafePay Agent, sẵn sàng hỗ trợ bạn giao dịch an toàn! " +
                'Bạn có thể nhắn tự nhiên như "Chuyển 500k cho thằng Nam", tải ảnh hóa đơn để chia tiền, ' +
                "hoặc hỏi mình về bất kỳ tính năng nào nhé.",
              decision: "CLARIFY",
              risk_score: 0.0,
              xai_reasons: [],
              draft: null,
              clarify_options: null,
            };
          }

          if (rawAcctMatch) {
            state.pendingSlots.set(convKey, {
              rawAcct: rawAcctMatch[0],
              sourceType: "CHAT_RAW_ACCT",
              note: message,
            });
            return {
              reply_text: `Mình đã ghi nhận tài khoản ${maskAccount(rawAcctMatch[0])}. Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500.000đ)`,
              decision: "CLARIFY",
              risk_score: 0.0,
              xai_reasons: [],
              draft: null,
              clarify_options: null,
            };
          }

          if (inlineMatches.length === 1) {
            const c = inlineMatches[0];
            state.pendingSlots.set(convKey, {
              contactId: c.contact_id,
              contactQuery: message,
              bankCode: c.bank_code,
              sourceType: "CHAT_CONTACT",
              note: message,
            });
            return {
              reply_text: `Mình tìm thấy ${c.full_name} (${c.bank_code} ${maskAccount(c.account_number)}) trong danh bạ. Bạn muốn chuyển bao nhiêu tiền ạ? (VD: 200k, 500 nghìn)`,
              decision: "CLARIFY",
              risk_score: 0.0,
              xai_reasons: [],
              draft: null,
              clarify_options: null,
            };
          }

          if (inlineMatches.length >= 2) {
            state.clarifyStore.set(intentId, {
              contactQuery: message,
              sourceType: "CHAT_CONTACT",
              note: message,
            });
            return {
              reply_text: "Mình tìm thấy nhiều người nhận trùng tên. Bạn chọn đúng người bên dưới rồi nhắn kèm số tiền muốn chuyển nhé!",
              decision: "CLARIFY",
              risk_score: 0.0,
              xai_reasons: [
                "Contact Disambiguation: Có nhiều danh bạ trùng tên, không tự ý đoán người nhận",
              ],
              draft: null,
              clarify_options: {
                kind: "CONTACT",
                options: inlineMatches.map((m) => ({
                  label: `${m.full_name} — ${m.bank_code} ${maskAccount(m.account_number)}`,
                  contact_id: m.contact_id,
                })),
              },
            };
          }

          return {
            reply_text:
              'Bạn muốn chuyển bao nhiêu tiền và gửi cho ai ạ? Bạn có thể nhắn ví dụ: "Chuyển 500k cho thằng Nam" hoặc kèm số tài khoản ngân hàng.',
            decision: "CLARIFY",
            risk_score: 0.0,
            xai_reasons: [],
            draft: null,
            clarify_options: null,
          };
        }
      } else {
        amount = parsed.amount;
      }
    }
  }

  if (amount > state.balance) {
    throw new Error("Số dư ví không đủ để thực hiện giao dịch này.");
  }

  // Phân giải người nhận
  let chosenContact: ContactView | undefined;
  if (effectiveContactId) {
    chosenContact = state.contacts.find(
      (c) => c.contact_id === effectiveContactId
    );
  } else if (!effectiveRawAcct) {
    const querySource = effectiveContactQuery ?? message;
    const matches = findMatchingContacts(querySource);
    if (matches.length >= 2) {
      state.clarifyStore.set(intentId, {
        amount,
        contactQuery: querySource,
        sourceType: "CHAT_CONTACT",
        note: effectiveNote,
      });
      return {
        reply_text: "Tìm thấy nhiều người nhận trùng tên. Vui lòng chọn đúng người.",
        decision: "CLARIFY",
        risk_score: 0.0,
        xai_reasons: [
          "Contact Disambiguation: Có nhiều danh bạ trùng tên, không tự ý đoán người nhận",
        ],
        draft: null,
        clarify_options: {
          kind: "CONTACT",
          options: matches.map((m) => ({
            label: `${m.full_name} — ${m.bank_code} ${maskAccount(m.account_number)}`,
            contact_id: m.contact_id,
          })),
        },
      };
    }
    if (matches.length === 0) {
      state.pendingSlots.set(convKey, {
        amount,
        sourceType: "CHAT_CONTACT",
        note: effectiveNote,
      });
      return {
        reply_text:
          `Mình chưa tìm thấy người nhận phù hợp cho giao dịch ${new Intl.NumberFormat("vi-VN").format(amount)} VNĐ. ` +
          "Bạn muốn chuyển cho ai trong danh bạ hay tới số tài khoản nào ạ?",
        decision: "CLARIFY",
        risk_score: 0.0,
        xai_reasons: ["CONTACT_NOT_FOUND: Không khớp danh bạ nào."],
        draft: null,
        clarify_options: null,
      };
    }
    chosenContact = matches[0];
  }

  const recipientName = chosenContact
    ? chosenContact.full_name
    : "Tài khoản nhận trực tiếp";
  const recipientAcct = chosenContact
    ? chosenContact.account_number
    : effectiveRawAcct ?? "9009998888";
  const bankCode = chosenContact ? chosenContact.bank_code : "MB";
  const isTrusted = chosenContact?.trust_level === "TRUSTED";
  const canAutoPass =
    isTrusted &&
    !effectiveRawAcct &&
    amount <= state.auto_approve_limit &&
    state.daily_transferred + amount < 20_000_000;

  const txId = nextTxId();
  const draft: DraftObject = {
    tx_id: txId,
    recipient_name: recipientName,
    recipient_account: recipientAcct,
    bank_code: bankCode,
    amount,
    note: effectiveNote,
    source_type: effectiveRawAcct ? "CHAT_RAW_ACCT" : "CHAT_CONTACT",
    suggested_alias: null,
    status: canAutoPass ? "COMPLETED" : "DRAFT",
  };

  state.drafts.set(txId, draft);

  if (canAutoPass) {
    state.balance -= amount;
    state.daily_transferred += amount;
    state.recent_transactions.unshift({
      tx_id: txId,
      recipient_name: recipientName,
      bank_code: bankCode,
      amount,
      note: draft.note,
      completed_at: "Vừa xong",
    });
    const res: ChatApiResponse = {
      reply_text: "Giao dịch dưới hạn mức tin cậy đã được tự động phê duyệt an toàn.",
      decision: "PASS_AUTO",
      risk_score: 0.02,
      xai_reasons: [
        "Danh bạ tin cậy (TRUSTED) & số tiền nằm trong hạn mức tự duyệt",
        "Privacy Proxy đã ẩn danh 100% PII trước khi xử lý",
      ],
      draft,
      new_balance: state.balance,
    };
    state.intentResponses.set(intentId, res);
    return res;
  }

  const res: ChatApiResponse = {
    reply_text: "Đã tạo bản nháp từ dữ liệu DB. Vui lòng kiểm tra và xác thực PIN/Sinh trắc học.",
    decision: "REQUIRE_HITL",
    risk_score: 0.002,
    xai_reasons: [
      "Kiểm tra danh sách đen & hành vi: An toàn (99.8%)",
      "Yêu cầu xác thực HITL (PIN / Sinh trắc học) để phê duyệt chuyển tiền",
    ],
    draft,
  };
  state.intentResponses.set(intentId, res);
  return res;
}

export async function confirmSandboxDraft(
  txId: string,
  pinCode: string,
  saveAlias = false
): Promise<ConfirmApiResponse> {
  await new Promise((resolve) => setTimeout(resolve, 260));
  const draft = state.drafts.get(txId);
  if (!draft) {
    throw new Error("Không tìm thấy bản nháp giao dịch.");
  }
  if (pinCode !== DEMO_PIN) {
    throw new Error("Mã PIN không chính xác (PIN demo: 123456).");
  }
  if (draft.status === "COMPLETED") {
    return {
      status: "COMPLETED",
      new_balance: state.balance,
      tx_id: txId,
      alias_saved: null,
    };
  }
  if (draft.status !== "DRAFT") {
    throw new Error("Bản nháp giao dịch này không thể xác nhận.");
  }
  if (draft.amount > state.balance) {
    throw new Error("Số dư ví không đủ.");
  }

  state.balance -= draft.amount;
  state.daily_transferred += draft.amount;
  draft.status = "COMPLETED";

  state.recent_transactions.unshift({
    tx_id: txId,
    recipient_name: draft.recipient_name,
    bank_code: draft.bank_code,
    amount: draft.amount,
    note: draft.note,
    completed_at: "Vừa xong",
  });

  const aliasSaved =
    saveAlias && draft.source_type !== "OCR_RECEIPT" && draft.suggested_alias
      ? draft.suggested_alias
      : null;

  return {
    status: "COMPLETED",
    new_balance: state.balance,
    tx_id: txId,
    alias_saved: aliasSaved,
  };
}

export async function cancelSandboxDraft(
  txId: string
): Promise<{ status: "CANCELLED"; tx_id: string }> {
  await new Promise((resolve) => setTimeout(resolve, 180));
  const draft = state.drafts.get(txId);
  if (draft && draft.status === "DRAFT") {
    draft.status = "CANCELLED";
  }
  return { status: "CANCELLED", tx_id: txId };
}
