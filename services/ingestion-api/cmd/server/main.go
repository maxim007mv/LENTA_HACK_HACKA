package main

import (
	"encoding/json"
	"log"
	"net/http"
	"os"
	"time"
)

type serviceInfo struct {
	Name        string `json:"name"`
	Version     string `json:"version"`
	ListenAddr  string `json:"listen_addr"`
	StartedAt   string `json:"started_at"`
	Description string `json:"description"`
}

func main() {
	addr := env("INGESTION_HTTP_ADDR", ":8080")
	startedAt := time.Now().UTC().Format(time.RFC3339)

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, map[string]string{
			"status": "ok",
		})
	})

	mux.HandleFunc("/readyz", func(w http.ResponseWriter, r *http.Request) {
		writeJSON(w, http.StatusOK, serviceInfo{
			Name:        "ingestion-api",
			Version:     "0.1.0",
			ListenAddr:  addr,
			StartedAt:   startedAt,
			Description: "HTTP bootstrap for the future gRPC ingestion gateway",
		})
	})

	log.Printf("ingestion-api listening on %s", addr)
	if err := http.ListenAndServe(addr, mux); err != nil {
		log.Fatal(err)
	}
}

func env(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		http.Error(w, err.Error(), http.StatusInternalServerError)
	}
}

