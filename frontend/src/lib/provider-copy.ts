export function providerName(provider?: string): string {
  const normalized = (provider ?? "").trim().toLowerCase();
  if (normalized === "groq") return "Groq";
  if (normalized === "tokenharbor") return "TokenHarbor";
  return "configured model provider";
}

export function providerPrivacyNote(provider?: string): string {
  const name = providerName(provider);
  const target = name === "configured model provider" ? `the ${name}` : name;
  return `Questions and retrieved evidence are sent to ${target} for answer generation. Conversation memory lasts for this session. When LangSmith is enabled, questions, evidence and model outputs are also recorded there.`;
}

export function providerPresentationLabel(status: string): string {
  const normalized = status.toLowerCase();
  if (normalized.startsWith("direct_")) return `${providerName(normalized.slice("direct_".length))} configured · OpenUI`;
  if (["verified_text_fallback", "text_fallback"].includes(normalized)) return "Verified text only";
  if (["ready", "available", "configured"].includes(normalized)) return "OpenUI available";
  if (["missing_key", "needs_key", "not_configured", "disabled", "setup_pending", "api_key_missing", "missing_api_key"].includes(normalized)) return "Generated layouts unavailable";
  if (normalized === "unknown") return "OpenUI status unknown";
  return `OpenUI ${normalized.replace(/[_-]+/g, " ")}`;
}
