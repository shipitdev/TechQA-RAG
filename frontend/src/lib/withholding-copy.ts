const clarificationFallback = "Refine your question with the missing system, version, or context and ask again.";
const insufficientFallback = "Try a narrower question or check that the relevant documents are in this knowledge base.";

export function nonAnswerCopy(status: string, reason?: string): { title: string; body: string } {
  const clarification = status === "needs_clarification";
  const title = clarification
    ? "A detail is needed before I can answer."
    : "I couldn’t verify an answer from the available sources.";
  if (reason === "no_evidence") {
    return { title, body: "No supporting evidence was retrieved for this question. Try rephrasing it or check that the relevant documents are indexed." };
  }
  if (reason === "version_conflict") {
    return { title, body: "The sources describe conflicting version or applicability conditions, so no single answer can be verified. Clarify the product or version, or inspect the source excerpts." };
  }
  if (["clarification_required", "writer_needs_clarification", "followup_clarification_required"].includes(reason ?? "")) {
    return { title, body: "More detail is needed about the product, version, or issue before an answer can be verified." };
  }
  if (["missing_steps", "incomplete_answer"].includes(reason ?? "")) {
    return { title, body: "The available sources do not cover every required part. Try a more specific question or inspect the source excerpts." };
  }
  if (["writer_insufficient_evidence", "unsupported_claims", "unsupported_answer", "evidence_gap"].includes(reason ?? "")) {
    return { title, body: "The available sources do not support a complete answer. Inspect the source excerpts or ask a narrower question." };
  }
  return { title, body: clarification ? clarificationFallback : insufficientFallback };
}
