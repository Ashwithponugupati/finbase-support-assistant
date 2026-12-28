import Sources from "./Sources.jsx";

export default function Message({ message, onRetry }) {
  if (message.role === "user") return <p className="message user">{message.text}</p>;
  if (message.role === "error") {
    return (
      <div className="message error" role="alert">
        {message.text} <button className="quiet" onClick={() => onRetry(message.retry)}>Try again</button>
      </div>
    );
  }
  return (
    <div className={`message assistant ${message.status}`}>
      {message.status === "not_found" && <strong className="label">Not in our documents</strong>}
      {message.note && <p className="note">{message.note}</p>}
      <p className="answer">{message.answer}</p>
      {message.sources.length > 0 && <Sources sources={message.sources} />}
    </div>
  );
}
