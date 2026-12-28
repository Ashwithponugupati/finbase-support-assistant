import { useEffect, useRef, useState } from "react";
import { askQuestion, resetConversation } from "./api.js";
import Message from "./components/Message.jsx";

const TOPICS = [
  ["Fixed deposits", "What is the minimum FD deposit?"],
  ["UPI & refunds", "My UPI payment failed but money was debited. When will I get it back?"],
  ["Credit cards", "How do I get the Luxe card annual fee waived?"],
  ["Savings", "Is there a minimum balance for the savings account?"],
  ["Personal loans", "What is the foreclosure charge if I close my loan within 18 months?"],
  ["KYC & security", "What do I need for Video KYC?"],
];

export default function App() {
  const [messages, setMessages] = useState([]);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const conversation = useRef(crypto.randomUUID());
  const end = useRef(null);
  const input = useRef(null);

  useEffect(() => {
    // Braces matter: some browsers return a promise here, and React would treat it as a cleanup function.
    end.current?.scrollIntoView({ block: "end" });
  }, [messages, busy]);

  async function send(question) {
    question = question.trim();
    if (!question || busy) return;
    const id = conversation.current;
    setMessages((m) => [...m, { role: "user", text: question }]);
    setText("");
    setBusy(true);
    let reply;
    try {
      reply = { role: "assistant", ...(await askQuestion(question, id)) };
    } catch (e) {
      reply = { role: "error", text: e.message, retry: question };
    }
    if (id === conversation.current) {
      setMessages((m) => [...m, reply]);
      setBusy(false);
      input.current?.focus();
    }
  }

  function startOver() {
    resetConversation(conversation.current);
    conversation.current = crypto.randomUUID();
    setMessages([]);
    setBusy(false);
  }

  return (
    <div className="app">
      <header>
        <h1>FinBase Support</h1>
        {messages.length > 0 && <button className="quiet" onClick={startOver}>New chat</button>}
      </header>

      <main aria-live="polite">
        {messages.length === 0 && (
          <section className="welcome">
            <h2>How can we help?</h2>
            <p>Answers come from FinBase policy documents, with the source shown under each one.</p>
            <ul>
              {TOPICS.map(([topic, question]) => (
                <li key={topic}>
                  <button onClick={() => send(question)}>
                    <strong>{topic}</strong>
                    <span>{question}</span>
                  </button>
                </li>
              ))}
            </ul>
          </section>
        )}
        {messages.map((m, i) => <Message key={i} message={m} onRetry={send} />)}
        {busy && <p className="thinking" role="status">Checking the policy documents…</p>}
        <div ref={end} />
      </main>

      <form onSubmit={(e) => { e.preventDefault(); send(text); }}>
        <input
          ref={input}
          value={text}
          onChange={(e) => setText(e.target.value)}
          placeholder="Ask about deposits, cards, loans, UPI or KYC"
          aria-label="Your question"
          maxLength={500}
          autoFocus
        />
        <button disabled={busy || !text.trim()}>Send</button>
      </form>
    </div>
  );
}
