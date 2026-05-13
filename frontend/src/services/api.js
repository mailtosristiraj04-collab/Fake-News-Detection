import axios from "axios";

const api = axios.create({
  baseURL: import.meta.env.VITE_API_BASE_URL || "http://127.0.0.1:8000",
});

export async function fetchHealth() {
  const { data } = await api.get("/health");
  return data;
}

export async function fetchModelInfo() {
  const { data } = await api.get("/model-info");
  return data;
}

export async function predictNews(payload) {
  const { data } = await api.post("/predict", payload);
  return data;
}

export async function predictFromUrl(url) {
  const { data } = await api.post("/predict/url", { url });
  return data;
}

