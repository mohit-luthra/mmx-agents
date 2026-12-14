import { create } from "zustand";

interface Toast { id: number; text: string; error?: boolean }

interface UiState {
  toasts: Toast[];
  notify: (text: string, error?: boolean) => void;
  dismiss: (id: number) => void;
}

let seq = 0;
export const useUi = create<UiState>((set) => ({
  toasts: [],
  notify: (text, error) => {
    const id = ++seq;
    set((s) => ({ toasts: [...s.toasts, { id, text, error }] }));
    setTimeout(() => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })), 5000);
  },
  dismiss: (id) => set((s) => ({ toasts: s.toasts.filter((t) => t.id !== id) })),
}));
