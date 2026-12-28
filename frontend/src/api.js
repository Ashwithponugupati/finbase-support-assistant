const BASE = import.meta.env.VITE_API_URL ?? "";

export async function askQuestion(question, conversationId) {
  let response;
  try {
    response = await fetch(`${BASE}/api/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question, conversation_id: conversationId }),
    });
  } catch {
    throw new Error("Can't reach the server. Check your connection and try again.");
  }
  if (!response.ok) {
    const body = await response.json().catch(() => null);
    throw new Error(typeof body?.detail === "string" ? body.detail : "That question could not be sent. Please rephrase it.");
  }
  return response.json();
}

export function resetConversation(conversationId) {
  return fetch(`${BASE}/api/conversations/${conversationId}`, { method: "DELETE" }).catch(() => {});
}

export const pdfUrl = (source) => `${BASE}/api/documents/${source.document}#page=${source.page}`;
