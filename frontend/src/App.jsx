import { useState } from "react";
import { FiBookOpen, FiSend, FiMessageSquare } from "react-icons/fi";
import axios from "axios";

const App = () => {
  const [question, setQuestion] = useState("");
  const [answer, setAnswer] = useState("");
  const [loading, setLoading] = useState(false);
  const [sources, setSources] = useState([]);

  const handleSubmit = async (e) => {
    e.preventDefault();

    if (!question.trim()) return;

    try {
      setLoading(true);
      setAnswer("");
      setSources([]);

      const response = await axios.post(`${import.meta.env.VITE_API_URL}/ask`, {
        question: question,
      });

      // console.log("Complete API Response:", response.data);

      setAnswer(response.data.answer);
      setSources(response.data.sources || []);
    } catch (error) {
      console.error("API Error:", error);

      setAnswer(
        error.response?.data?.detail ||
          "Something went wrong. Please try again.",
      );
    } finally {
      setLoading(false);
    }
  };
  return (
    <div className="min-h-screen bg-slate-100 text-slate-800 flex flex-col">
      {/* Header */}
      <header className="w-full bg-white border-b border-slate-200">
        <div className="max-w-4xl mx-auto px-6 py-5 flex items-center gap-3">
          <div className="bg-indigo-100 p-2.5 rounded-xl">
            <FiBookOpen className="text-indigo-600 text-2xl" />
          </div>

          <div>
            <h1 className="text-xl font-semibold tracking-wide">
              RAG Teaching Assistant
            </h1>

            <p className="text-xs text-slate-500">
              AI-powered course learning assistant
            </p>
          </div>
        </div>
      </header>

      {/* Main Section */}
      <main className="flex-1 w-full max-w-3xl mx-auto px-6 py-16">
        {/* Introduction */}
        <div className="text-center mb-12">
          <div className="inline-flex items-center gap-2 bg-indigo-50 text-indigo-600 px-4 py-2 rounded-full text-sm mb-6">
            <span className="w-2 h-2 bg-green-500 rounded-full"></span>
            Your course assistant is ready
          </div>

          <h2 className="text-4xl md:text-5xl font-bold leading-tight mb-5 text-slate-800">
            Learn smarter with
            <span className="block text-indigo-600">AI Assistance.</span>
          </h2>

          <p className="text-slate-500 text-base md:text-lg max-w-xl mx-auto leading-relaxed">
            Ask anything about your course content. Get clear, simple answers
            powered by your learning material.
          </p>
        </div>

        {/* Question Input */}
        <form
          onSubmit={handleSubmit}
          className="bg-white border border-slate-200 rounded-2xl p-3 shadow-lg shadow-slate-200/60"
        >
          <textarea
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            placeholder="Ask your question here..."
            rows={3}
            className="w-full bg-transparent resize-none outline-none text-slate-800 placeholder:text-slate-400 p-3 text-base"
          />

          <div className="flex justify-between items-center border-t border-slate-200 pt-3 px-2">
            <span className="text-xs text-slate-500">
              Ask questions from your course
            </span>

            <button
              type="submit"
              disabled={!question.trim() || loading}
              className="flex items-center gap-2 bg-indigo-600 hover:bg-indigo-500 disabled:opacity-40 disabled:cursor-not-allowed text-white px-5 py-2.5 rounded-xl text-sm font-medium transition-all"
            >
              {loading ? "Thinking..." : "Ask Question"}
              <FiSend />
            </button>
          </div>
        </form>

        {/* Answer Section */}
        <section className="mt-10">
          {answer ? (
            <div className="bg-white border border-slate-200 rounded-2xl p-6 shadow-sm">
              <div className="flex items-center gap-3 mb-5">
                <div className="bg-indigo-100 p-2 rounded-lg">
                  <FiMessageSquare className="text-indigo-600 text-xl" />
                </div>

                <h3 className="font-semibold text-lg text-slate-800">Answer</h3>
              </div>

              <p className="text-slate-600 leading-8 whitespace-pre-wrap">
                {answer}
              </p>

              {sources.length > 0 && (
                <div className="mt-6 pt-5 border-t border-slate-200">
                  <h4 className="text-sm font-semibold text-slate-700 mb-3">
                    Sources
                  </h4>
                  <ul className="space-y-2">
                    {sources.map((s, i) => (
                      <li
                        key={i}
                        className="text-sm bg-slate-50 border border-slate-200 rounded-lg p-3"
                      >
                        <span className="font-medium text-indigo-600">
                          Video {s.video_number} · {s.start_time} – {s.end_time}
                        </span>
                        <p className="text-slate-500 mt-1">{s.video_title}</p>
                        <p className="text-slate-600 mt-1 italic">
                          "{s.content.trim()}"
                        </p>
                      </li>
                    ))}
                  </ul>
                </div>
              )}
            </div>
          ) : (
            <div className="text-center py-10 bg-white border border-dashed border-slate-300 rounded-2xl">
              <FiMessageSquare className="text-3xl text-slate-400 mx-auto mb-4" />

              <h3 className="text-slate-700 font-medium mb-2">
                Your answer will appear here
              </h3>

              <p className="text-slate-500 text-sm">
                Enter a question above to get started.
              </p>
            </div>
          )}
        </section>
      </main>

      {/* Footer */}
      <footer className="text-center py-5 border-t border-slate-200 bg-white">
        <p className="text-slate-500 text-xs">
          Powered by LangChain · ChromaDB · Ollama
        </p>
      </footer>
    </div>
  );
};

export default App;
