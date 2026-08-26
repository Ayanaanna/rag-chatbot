import { useState } from "react";
import "./App.css";

function App() {
  const [message, setMessage] = useState("");
  const [messages, setMessages] = useState([]);
  const [file, setFile] = useState(null);
  const [uploading, setUploading] = useState(false);
  const [loading, setLoading] = useState(false);

  // -------------------------
  // Upload document
  // -------------------------

  const uploadDocument = async () => {
    if (!file) return;

    setUploading(true);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch(
        "http://127.0.0.1:8000/upload",
        {
          method: "POST",
          body: formData,
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(data.detail || "Upload failed");
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: `📄 ${data.filename} uploaded successfully. ${data.chunks} chunks were processed.`,
        },
      ]);

      setFile(null);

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


  // -------------------------
  // Send question
  // -------------------------

  const sendMessage = async () => {
    if (!message.trim() || loading) return;

    const userMessage = message;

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
      const response = await fetch(
        "http://127.0.0.1:8000/chat",
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            message: userMessage,
          }),
        }
      );

      const data = await response.json();

      if (!response.ok) {
        throw new Error(
          data.detail || `Server error: ${response.status}`
        );
      }

      setMessages((prev) => [
        ...prev,
        {
          role: "assistant",
          text: data.answer,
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


  // -------------------------
  // Enter key
  // -------------------------

  const handleKeyDown = (event) => {
    if (event.key === "Enter") {
      sendMessage();
    }
  };


  return (
    <div className="app">

      <div className="chat-container">

        <div className="header">
          <h1>🤖 RAG Assistant</h1>
          <p>Upload a document and ask questions</p>
        </div>


        {/* Upload section */}

        <div className="upload-area">

          <input
            type="file"
            accept=".pdf"
            onChange={(e) => setFile(e.target.files[0])}
          />

          <button
            onClick={uploadDocument}
            disabled={!file || uploading}
          >
            {uploading ? "Uploading..." : "Upload PDF"}
          </button>

        </div>


        {/* Messages */}

        <div className="messages">

          {messages.length === 0 && (
            <div className="welcome">
              <h2>Welcome!</h2>
              <p>
                Upload a PDF and ask questions about it.
              </p>
            </div>
          )}


          {messages.map((msg, index) => (
            <div
              key={index}
              className={`message ${msg.role}`}
            >
              <div className="bubble">
                {msg.text}
              </div>
            </div>
          ))}


          {loading && (
            <div className="message assistant">
              <div className="bubble">
                Thinking...
              </div>
            </div>
          )}

        </div>


        {/* Question input */}

        <div className="input-area">

          <input
            type="text"
            placeholder="Ask something..."
            value={message}
            onChange={(e) => setMessage(e.target.value)}
            onKeyDown={handleKeyDown}
          />

          <button onClick={sendMessage}>
            Send
          </button>

        </div>

      </div>

    </div>
  );
}

export default App;