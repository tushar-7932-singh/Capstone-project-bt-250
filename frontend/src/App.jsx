
import { useState } from "react";
import "./App.css";

function App() {
  const [file, setFile] = useState(null);
  const [preview, setPreview] = useState(null);
  const [result, setResult] = useState(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState("");
  const [uploadKey, setUploadKey] = useState(0);

  const handleFileChange = (e) => {
    const selectedFile = e.target.files[0];

    if (!selectedFile) return;

    setFile(selectedFile);
    setPreview(URL.createObjectURL(selectedFile));
    setResult(null);
    setError("");
  };

  const handleClassify = async () => {
    if (!file) {
      setError("Please upload a leaf image first.");
      return;
    }

    setLoading(true);
    setError("");
    setResult(null);

    const formData = new FormData();
    formData.append("file", file);

    try {
      const response = await fetch("https://capstone-project-bt-250.onrender.com/classify", {
        method: "POST",
        body: formData,
      });

      if (!response.ok) {
        throw new Error("Classification request failed.");
      }

      const data = await response.json();
      setResult(data);
    } catch (err) {
      setError("Unable to connect to backend. Make sure the API is running.");
    } finally {
      setLoading(false);
    }
  };

  const handleReset = () => {
    setFile(null);
    setPreview(null);
    setResult(null);
    setError("");
    setUploadKey((prev) => prev + 1);
  };

  const getLabelName = (label) => {
    const names = {
      FN: "Healthy / Full Nutrients",
      "-N": "Nitrogen Deficiency",
      "-P": "Phosphorus Deficiency",
      "-K": "Potassium Deficiency",
    };

    return names[label] || label;
  };

  const getImageUrl = (path) => {
  const encodedPath = path
    .split("/")
    .map((part) => encodeURIComponent(part))
    .join("/");

  return `https://capstone-project-bt-250.onrender.com/reference/${encodedPath}`;
};

  return (
    <div className="app">
      <header className="header">
        <div className="brand">
          <div className="brand-icon">🌿</div>
          <div>
            <h1>Hydroponics CBIR</h1>
            <p>Plant Nutrient Analysis System</p>
          </div>
        </div>

        <div className="status">
          <span className="status-dot"></span>
          System Online
        </div>
      </header>

      <main className="container">
        <section className="hero">
          <span className="tag">AI-POWERED PLANT ANALYSIS</span>
          <h2>Identify Nutrient Deficiencies</h2>
          <p>
            Upload a hydroponic plant leaf image to retrieve visually similar
            reference images and identify potential nutrient deficiencies.
          </p>
        </section>

        <section className="workspace">
          <div className="upload-card">
            <h3>Upload Leaf Image</h3>
            <p className="subtext">
              Select an image of a plant leaf for analysis.
            </p>

            <label className="upload-area">
              {preview ? (
                <img src={preview} alt="Uploaded leaf preview" />
              ) : (
                <div className="upload-placeholder">
                  <div className="upload-icon">📷</div>
                  <h4>Choose an image</h4>
                  <p>Click here to browse your files</p>
                  <span>PNG, JPG, JPEG</span>
                </div>
              )}

              <input
                key={uploadKey}
                type="file"
                accept="image/*"
                onChange={handleFileChange}
              />
            </label>

            {file && <p className="file-name">{file.name}</p>}

            <button
              className="analyze-button"
              onClick={handleClassify}
              disabled={!file || loading}
            >
              {loading ? "Analyzing Image..." : "Analyze Leaf"}
            </button>

            {error && <p className="error">{error}</p>}
          </div>

          <div className="result-card">
            <h3>Diagnosis Result</h3>
            <p className="subtext">Predicted nutrient condition</p>

            {result ? (
              <div className="diagnosis">
                <div className="result-icon">🌱</div>
                <span className="result-label">Predicted Category</span>
                <h2>{getLabelName(result.prediction)}</h2>
                <p className="raw-label">
                  Class Code: {result.prediction}
                </p>
              </div>
            ) : (
              <div className="empty-result">
                <div className="empty-icon">🔬</div>
                <h4>Awaiting Analysis</h4>
                <p>
                  Your diagnosis will appear here after the image is analyzed.
                </p>
              </div>
            )}
          </div>
        </section>

        {result && (
          <section className="matches-section">
            <div className="section-heading">
              <div>
                <h3>Similar Reference Images</h3>
                <p>
                  Top matching images retrieved from the reference dataset.
                </p>
              </div>
              <span className="match-count">
                {result.results.length} Matches
              </span>
            </div>

            <div className="matches-grid">
              {result.results.map((item, index) => (
                <div className="match-card" key={index}>
                  <div className="match-number">Match {index + 1}</div>

                  <div className="match-image-placeholder">
                    <img
                      src={getImageUrl(item.path)}
                      alt={`Retrieved reference leaf ${index + 1}`}
                      onError={(e) => {
                        e.currentTarget.style.display = "none";
                      }}
                    />
                  </div>

                  <div className="match-info">
                    <h4>{getLabelName(item.label)}</h4>
                    <p>Class: {item.label}</p>

                    <div className="similarity">
                      <span>Similarity</span>
                      <strong>
                        {(item.similarity * 100).toFixed(2)}%
                      </strong>
                    </div>
                  </div>
                </div>
              ))}
            </div>

            <button className="reset-button" onClick={handleReset}>
              ↻ Test Another Image
            </button>
          </section>
        )}
      </main>

      <footer>
        <p>
          Content-Based Image Retrieval · Deep Feature Fusion ·
          Hydroponic Nutrient Analysis
        </p>
      </footer>
    </div>
  );
}

export default App;
