package main

import (
	"log"
	"os"
	"time"
)

func main() {
	pollInterval := env("WORKER_POLL_INTERVAL", "5s")
	interval, err := time.ParseDuration(pollInterval)
	if err != nil {
		log.Fatalf("invalid WORKER_POLL_INTERVAL %q: %v", pollInterval, err)
	}
	log.Printf("worker bootstrap started, poll interval=%s", pollInterval)

	ticker := time.NewTicker(interval)
	defer ticker.Stop()

	for range ticker.C {
		log.Println("worker heartbeat: queue polling not implemented yet")
	}
}

func env(key, fallback string) string {
	if value := os.Getenv(key); value != "" {
		return value
	}
	return fallback
}
