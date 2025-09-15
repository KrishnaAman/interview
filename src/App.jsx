import React from "react";
import { BrowserRouter, Routes, Route } from "react-router-dom";
import Interview from "./pages/Interview"; // Make sure Interview.jsx is in src/pages

function App() {
  return (
    <BrowserRouter>
      <Routes>
        <Route path="/" element={<Interview candidateId="test123" />} />
      </Routes>
    </BrowserRouter>
  );
}

export default App;
