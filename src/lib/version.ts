import { useEffect, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";

/** Versión de la app instalada (la del ejecutable). */
export function useVersion() {
  const [v, setV] = useState("");
  useEffect(() => void getVersion().then(setV), []);
  return v;
}
