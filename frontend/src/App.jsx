import { useRef, useState } from "react";
import "./App.css";

const API_URL = import.meta.env.VITE_API_URL;

function Icon({ type, size = 18 }) {
  const common = {
    width: size,
    height: size,
    viewBox: "0 0 24 24",
    fill: "none",
    stroke: "currentColor",
    strokeWidth: 1.8,
    strokeLinecap: "round",
    strokeLinejoin: "round",
  };

  const paths = {
    sparkle: (
      <>
        <path d="M12 3l1.2 4.8L18 9l-4.8 1.2L12 15l-1.2-4.8L6 9l4.8-1.2L12 3z" />
        <path d="M18.5 14.5l.7 2.8 2.8.7-2.8.7-.7 2.8-.7-2.8-2.8-.7 2.8-.7.7-2.8z" />
      </>
    ),
    plus: <path d="M12 5v14M5 12h14" />,
    upload: (
      <>
        <path d="M12 16V4" />
        <path d="M8 8l4-4 4 4" />
        <path d="M5 20h14" />
      </>
    ),
    paperclip: (
      <path d="M20.5 11.5l-8.1 8.1a5 5 0 01-7.1-7.1l8.6-8.6a3.5 3.5 0 015 5l-8.6 8.6a2 2 0 11-2.8-2.8l8.1-8.1" />
    ),
    arrow: (
      <>
        <path d="M12 19V5" />
        <path d="M6 11l6-6 6 6" />
      </>
    ),
    pdf: (
      <>
        <path d="M6 2h9l4 4v16H6z" />
        <path d="M14 2v5h5" />
        <path d="M8.5 15.5h2a1.5 1.5 0 000-3h-2v5" />
        <path d="M13 17.5v-5h1.5a2.5 2.5 0 010 5H13z" />
      </>
    ),
  };

  return <svg {...common}>{paths[type]}</svg>;
}

function App() {
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [file, setFile] = useState(null);
  const [documentId, setDocumentId] = useState("");
  const [currentFilename, setCurrentFilename] = useState("");
  const [currentChunks, setCurrentChunks] = useState(null);
  const [recentFiles, setRecentFiles] = useState([]);
  const [uploading, setUploading] = useState(false);
  const [loading, setLoading] = useState(false);

  const fileInputRef = useRef(null);

  const handleFileSelect = (event) => {
    const selectedFile = event.target.files?.[0];

    if (selectedFile) {
      setFile(selectedFile);
    }
  };

  const openFilePicker = () => {
    fileInputRef.current?.click();
  };

  const uploadDocument = async () => {
    if (!file) return;

    setUploading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(`${API_URL}/upload`, {
        method: "POST",
        body: formData,
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      setDocumentId(data.document_id);
      setCurrentFilename(data.filename);
      setCurrentChunks(data.chunks);

      setRecentFiles((prev) => [
        data.filename,
        ...prev.filter((name) => name !== data.filename),
      ]);

      setMessages([
        {
          role: "assistant",
          text: `${data.filename} is ready. You can now ask questions about the document.`,
        },
      ]);

      setFile(null);

      if (fileInputRef.current) {
        fileInputRef.current.value = "";
      }
    } catch (error) {
      console.error("Upload error:", error);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `Upload error: ${error.message}`,
        },
      ]);
    } finally {
      setUploading(false);
    }
  };

  const sendMessage = async () => {
    if (!message.trim() || loading) return;

    if (!documentId) {
      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: "Please upload a PDF before asking a question.",
        },
      ]);

      return;
    }

    const userMessage = message.trim();

    setMessages((prev) => [
      ...prev,
      {
        role: "user",
        text: userMessage,
      },
    ]);

    setMessage("");
    setLoading(true);

    try {
      const response = await fetch(`${API_URL}/chat`, {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
        },
        body: JSON.stringify({
          message: userMessage,
          document_id: documentId,
        }),
      });

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || `Server error: ${response.status}`);
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
          images: data.images || [],
        },
      ]);
    } catch (error) {
      console.error("Chat error:", error);

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `Error: ${error.message}`,
        },
      ]);
    } finally {
      setLoading(false);
    }
  };

  const handleKeyDown = (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      sendMessage();
    }
  };

  const startNewChat = () => {
    setMessages([]);
    setMessage("");
  };

  return (
    <div className="app-shell">
      {/* SIDEBAR */}
      <aside className="sidebar">
        <div className="brand">
          <div className="brand-icon">
            <Icon type="sparkle" size={18} />
          </div>
          <span>RAG Assistant</span>
        </div>

        <button className="new-chat-button" onClick={startNewChat}>
          <Icon type="plus" size={17} />
          <span>New Chat</span>
        </button>

        <button
          className="sidebar-upload-button"
          onClick={openFilePicker}
          disabled={uploading}
        >
          <Icon type="upload" size={16} />
          <span>{uploading ? "Uploading..." : "Upload PDF"}</span>
        </button>

        <input
          ref={fileInputRef}
          type="file"
          accept=".pdf"
          onChange={handleFileSelect}
          className="hidden-input"
        />

        {file && (
          <div className="selected-file">
            <div className="selected-file-icon">
              <Icon type="pdf" size={16} />
            </div>

            <div className="selected-file-info">
              <span className="selected-file-name">{file.name}</span>
              <button onClick={uploadDocument} disabled={uploading}>
                {uploading ? "Uploading..." : "Process PDF"}
              </button>
            </div>
          </div>
        )}

        <div className="sidebar-section">
          <div className="section-title">RECENT FILES</div>

          <div className="file-list">
            {recentFiles.length === 0 ? (
              <div className="empty-files">No documents yet</div>
            ) : (
              recentFiles.map((filename, index) => (
                <div
                  className={`file-item ${
                    filename === currentFilename ? "active" : ""
                  }`}
                  key={`${filename}-${index}`}
                >
                  <span className="file-icon">
                    <Icon type="pdf" size={15} />
                  </span>

                  <span className="file-name" title={filename}>
                    {filename}
                  </span>
                </div>
              ))
            )}
          </div>
        </div>
      </aside>

      {/* MAIN WORKSPACE */}
      <main className="workspace">
        {/* HEADER */}
        <header className="topbar">
          <div className="document-info">
            <div className="document-icon">
              <Icon type="pdf" size={17} />
            </div>

            <div className="document-text">
              <span className="document-name">
                {currentFilename || "No document selected"}
              </span>

              <span className="document-status">
                {currentFilename
                  ? currentChunks
                    ? `Ready · ${currentChunks} chunks`
                    : "Ready"
                  : "Upload a PDF to get started"}
              </span>
            </div>
          </div>

          <button className="topbar-upload" onClick={openFilePicker}>
            <Icon type="upload" size={15} />
            Upload
          </button>
        </header>

        {/* CHAT */}
        <section className="chat-area">
          <div className="messages">
            {messages.length === 0 ? (
              <div className="welcome">
                <div className="welcome-icon">
                  <Icon type="sparkle" size={24} />
                </div>

                <p className="welcome-label">RAG Assistant</p>

                <h1>Ask questions about your document</h1>

                <p className="welcome-description">
                  Upload a PDF and ask questions. Answers are generated from
                  the content of your document.
                </p>
              </div>
            ) : (
              <div className="conversation">
                {messages.map((msg, index) => (
                  <div
                    key={index}
                    className={`message-row ${msg.role}`}
                  >
                    {msg.role === "assistant" && (
                      <div className="assistant-avatar">
                        <Icon type="sparkle" size={16} />
                      </div>
                    )}

                    <div className="message-content">
                      <div className="message-label">
                        {msg.role === "assistant"
                          ? "RAG Assistant"
                          : "You"}
                      </div>

                      <div className="message-text">{msg.text}</div>

                      {msg.images && msg.images.length > 0 && (
                        <div className="visuals">
                          {msg.images.map((image, imageIndex) => (
                            <div className="visual-card" key={imageIndex}>
                              <div className="visual-header">
                                <span>
                                  Relevant PDF Visual
                                </span>

                                <a
                                  href={`${API_URL}${image}`}
                                  target="_blank"
                                  rel="noreferrer"
                                >
                                  Open
                                </a>
                              </div>

                              <div className="visual-image-wrapper">
                                <img
                                  src={`${API_URL}${image}`}
                                  alt={`Relevant PDF visual ${
                                    imageIndex + 1
                                  }`}
                                  className="pdf-image"
                                />
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  </div>
                ))}

                {loading && (
                  <div className="message-row assistant">
                    <div className="assistant-avatar">
                      <Icon type="sparkle" size={16} />
                    </div>

                    <div className="message-content">
                      <div className="message-label">RAG Assistant</div>

                      <div className="typing-indicator">
                        <span></span>
                        <span></span>
                        <span></span>
                      </div>
                    </div>
                  </div>
                )}
              </div>
            )}
          </div>

          {/* INPUT */}
          <div className="composer-section">
            <div className="composer">
              <button
                className="composer-icon"
                onClick={openFilePicker}
                title="Upload PDF"
              >
                <Icon type="paperclip" size={19} />
              </button>

              <input
                type="text"
                value={message}
                onChange={(e) => setMessage(e.target.value)}
                onKeyDown={handleKeyDown}
                disabled={!documentId || loading}
                placeholder={
                  documentId
                    ? "Ask anything about your document..."
                    : "Upload a PDF first..."
                }
              />

              <button
                className="send-button"
                onClick={sendMessage}
                disabled={
                  !documentId ||
                  loading ||
                  !message.trim()
                }
                title="Send"
              >
                <Icon type="arrow" size={17} />
              </button>
            </div>

            <div className="grounding-note">
              {currentFilename
                ? `ANSWERS ARE GROUNDED IN ${currentFilename.toUpperCase()}`
                : "UPLOAD A PDF TO START ASKING QUESTIONS"}
            </div>
          </div>
        </section>
      </main>
    </div>
  );
}

export default App;