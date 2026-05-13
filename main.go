package main

import (
	"bytes"
	"context"
	"encoding/csv"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"log"
	"mime/multipart"
	"net"
	"net/http"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"sort"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

var csvColumns = []string{
	"filename",
	"product_name",
	"price_default",
	"price_card",
	"price_discount",
	"barcode",
	"discount_amount",
	"id_sku",
	"print_datetime",
	"code",
	"additional_info",
	"color",
	"special_symbols",
	"frame_timestamp",
	"x_min",
	"y_min",
	"x_max",
	"y_max",
	"qr_code_barcode",
	"price1_qr",
	"price2_qr",
	"price3_qr",
	"price4_qr",
	"wholesale_level_1_count",
	"wholesale_level_1_price",
	"wholesale_level_2_count",
	"wholesale_level_2_price",
	"action_price_qr",
	"action_code_qr",
}

type Config struct {
	Addr           string
	FFmpegBin      string
	MLServiceURL   string
	Workers        int
	FrameFPS       int
	RetryCount     int
	RetryDelay     time.Duration
	HTTPTimeout    time.Duration
	MaxUploadBytes int64
}

type VideoInput struct {
	Filename string
	Reader   io.Reader
}

type FrameTask struct {
	Path           string
	Filename       string
	FrameTimestamp string
}

type Record map[string]string

type ProcessResult struct {
	CSV     []byte
	Records []Record
}

type UploadResponse struct {
	Count   int      `json:"count"`
	Records []Record `json:"records"`
}

type VideoProcessor interface {
	ExtractFrames(ctx context.Context, videoPath, framesDir string, fps int) error
}

type MLClient interface {
	Warmup(ctx context.Context) error
	PredictFrame(ctx context.Context, frame FrameTask) ([]Record, error)
}

type Orchestrator interface {
	ProcessVideo(ctx context.Context, input VideoInput) (ProcessResult, error)
}

type FFmpegVideoProcessor struct {
	Binary string
}

type HTTPMLClient struct {
	BaseURL    string
	Client     *http.Client
	RetryCount int
	RetryDelay time.Duration
}

type VideoOrchestratorService struct {
	videoProcessor VideoProcessor
	mlClient       MLClient
	workerCount    int
	frameFPS       int
}

type UploadHandler struct {
	service        Orchestrator
	maxUploadBytes int64
}

type workerResult struct {
	records []Record
	err     error
}

type statusError struct {
	Code int
	Body string
}

func (e *statusError) Error() string {
	return fmt.Sprintf("unexpected status %d: %s", e.Code, e.Body)
}

func main() {
	cfg := loadConfig()

	videoProcessor := &FFmpegVideoProcessor{Binary: cfg.FFmpegBin}
	mlClient := &HTTPMLClient{
		BaseURL: cfg.MLServiceURL,
		Client: &http.Client{
			Timeout: cfg.HTTPTimeout,
		},
		RetryCount: cfg.RetryCount,
		RetryDelay: cfg.RetryDelay,
	}
	orchestrator := &VideoOrchestratorService{
		videoProcessor: videoProcessor,
		mlClient:       mlClient,
		workerCount:    cfg.Workers,
		frameFPS:       cfg.FrameFPS,
	}
	uploadHandler := &UploadHandler{
		service:        orchestrator,
		maxUploadBytes: cfg.MaxUploadBytes,
	}

	mux := http.NewServeMux()
	mux.Handle("/upload", uploadHandler)
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodGet {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		writeJSON(w, http.StatusOK, map[string]string{"status": "ok"})
	})

	server := &http.Server{
		Addr:              cfg.Addr,
		Handler:           withCORS(mux),
		ReadHeaderTimeout: 10 * time.Second,
		IdleTimeout:       60 * time.Second,
	}

	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()

	errCh := make(chan error, 1)
	go func() {
		log.Printf("listening on %s", cfg.Addr)
		err := server.ListenAndServe()
		if err != nil && !errors.Is(err, http.ErrServerClosed) {
			errCh <- fmt.Errorf("listen and serve: %w", err)
			return
		}
		errCh <- nil
	}()

	select {
	case err := <-errCh:
		if err != nil {
			log.Fatal(err)
		}
	case <-ctx.Done():
		shutdownCtx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
		defer cancel()
		if err := server.Shutdown(shutdownCtx); err != nil {
			log.Fatal(fmt.Errorf("shutdown server: %w", err))
		}
		if err := <-errCh; err != nil {
			log.Fatal(err)
		}
	}
}

func loadConfig() Config {
	return Config{
		Addr:           envString("APP_ADDR", ":8080"),
		FFmpegBin:      envString("FFMPEG_BIN", "ffmpeg"),
		MLServiceURL:   strings.TrimRight(envString("ML_SERVICE_URL", "http://127.0.0.1:8001"), "/"),
		Workers:        envInt("WORKER_COUNT", 4),
		FrameFPS:       envInt("FRAME_FPS", 1),
		RetryCount:     envInt("ML_RETRY_COUNT", 2),
		RetryDelay:     envDuration("ML_RETRY_DELAY", 750*time.Millisecond),
		HTTPTimeout:    envDuration("ML_HTTP_TIMEOUT", 45*time.Second),
		MaxUploadBytes: envInt64("MAX_UPLOAD_BYTES", 512<<20),
	}
}

func envString(key, fallback string) string {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	return value
}

func envInt(key string, fallback int) int {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.Atoi(value)
	if err != nil || parsed <= 0 {
		return fallback
	}
	return parsed
}

func envInt64(key string, fallback int64) int64 {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := strconv.ParseInt(value, 10, 64)
	if err != nil || parsed <= 0 {
		return fallback
	}
	return parsed
}

func envDuration(key string, fallback time.Duration) time.Duration {
	value := strings.TrimSpace(os.Getenv(key))
	if value == "" {
		return fallback
	}
	parsed, err := time.ParseDuration(value)
	if err != nil || parsed <= 0 {
		return fallback
	}
	return parsed
}

func (h *UploadHandler) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Method == http.MethodOptions {
		w.WriteHeader(http.StatusNoContent)
		return
	}
	if r.Method != http.MethodPost {
		writeJSON(w, http.StatusMethodNotAllowed, map[string]string{"error": "method not allowed"})
		return
	}

	r.Body = http.MaxBytesReader(w, r.Body, h.maxUploadBytes)

	if err := r.ParseMultipartForm(32 << 20); err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": fmt.Sprintf("parse multipart form: %v", err)})
		return
	}
	if r.MultipartForm != nil {
		defer r.MultipartForm.RemoveAll()
	}

	file, header, err := r.FormFile("video")
	if err != nil {
		writeJSON(w, http.StatusBadRequest, map[string]string{"error": fmt.Sprintf("read form file: %v", err)})
		return
	}
	defer file.Close()

	result, err := h.service.ProcessVideo(r.Context(), VideoInput{
		Filename: header.Filename,
		Reader:   file,
	})
	if err != nil {
		writeJSON(w, http.StatusInternalServerError, map[string]string{"error": err.Error()})
		return
	}

	writeJSON(w, http.StatusOK, UploadResponse{
		Count:   len(result.Records),
		Records: finalizeRecords(result.Records),
	})
}

func buildCSVName(filename string) string {
	base := filepath.Base(filename)
	ext := filepath.Ext(base)
	name := strings.TrimSuffix(base, ext)
	if name == "" {
		name = "result"
	}
	return name + "_result.csv"
}

func (s *VideoOrchestratorService) ProcessVideo(ctx context.Context, input VideoInput) (ProcessResult, error) {
	tmpDir, err := os.MkdirTemp("", "lenta-orchestrator-*")
	if err != nil {
		return ProcessResult{}, fmt.Errorf("create temp dir: %w", err)
	}
	defer os.RemoveAll(tmpDir)

	videoPath := filepath.Join(tmpDir, sanitizeFilename(input.Filename))
	framesDir := filepath.Join(tmpDir, "frames")

	if err := os.MkdirAll(framesDir, 0o755); err != nil {
		return ProcessResult{}, fmt.Errorf("create frames dir: %w", err)
	}

	if err := saveUploadedVideo(videoPath, input.Reader); err != nil {
		return ProcessResult{}, fmt.Errorf("save uploaded video: %w", err)
	}

	warmupErrCh := make(chan error, 1)
	go func() {
		warmupErrCh <- s.mlClient.Warmup(ctx)
	}()

	if err := s.videoProcessor.ExtractFrames(ctx, videoPath, framesDir, s.frameFPS); err != nil {
		return ProcessResult{}, fmt.Errorf("extract frames: %w", err)
	}

	if err := <-warmupErrCh; err != nil {
		return ProcessResult{}, fmt.Errorf("warmup ml service: %w", err)
	}

	records, err := s.processFrames(ctx, framesDir, filepath.Base(input.Filename))
	if err != nil {
		return ProcessResult{}, fmt.Errorf("process frames: %w", err)
	}

	deduped := DeduplicateRecords(records)
	csvData, err := EncodeCSV(deduped)
	if err != nil {
		return ProcessResult{}, fmt.Errorf("encode csv: %w", err)
	}

	return ProcessResult{
		CSV:     csvData,
		Records: deduped,
	}, nil
}

func saveUploadedVideo(dst string, src io.Reader) error {
	file, err := os.Create(dst)
	if err != nil {
		return fmt.Errorf("create destination file: %w", err)
	}
	defer file.Close()

	if _, err := io.Copy(file, src); err != nil {
		return fmt.Errorf("copy video bytes: %w", err)
	}

	return nil
}

func sanitizeFilename(name string) string {
	base := filepath.Base(strings.TrimSpace(name))
	if base == "." || base == string(filepath.Separator) || base == "" {
		return "upload.mp4"
	}
	return base
}

func (p *FFmpegVideoProcessor) ExtractFrames(ctx context.Context, videoPath, framesDir string, fps int) error {
	pattern := filepath.Join(framesDir, "frame_%06d.jpg")
	args := []string{
		"-hide_banner",
		"-loglevel",
		"error",
		"-y",
		"-i",
		videoPath,
		"-vf",
		fmt.Sprintf("fps=%d", fps),
		pattern,
	}

	cmd := exec.CommandContext(ctx, p.Binary, args...)
	var stderr bytes.Buffer
	cmd.Stdout = io.Discard
	cmd.Stderr = &stderr

	if err := cmd.Run(); err != nil {
		message := strings.TrimSpace(stderr.String())
		if message == "" {
			message = err.Error()
		}
		return fmt.Errorf("run ffmpeg: %s: %w", message, err)
	}

	return nil
}

func (s *VideoOrchestratorService) processFrames(ctx context.Context, framesDir, sourceFilename string) ([]Record, error) {
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()

	jobs := make(chan FrameTask)
	results := make(chan workerResult)
	producerErrCh := make(chan error, 1)

	go func() {
		defer close(jobs)
		producerErrCh <- produceFrames(ctx, framesDir, sourceFilename, s.frameFPS, jobs)
	}()

	var wg sync.WaitGroup
	for i := 0; i < s.workerCount; i++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			s.worker(ctx, jobs, results)
		}()
	}

	go func() {
		wg.Wait()
		close(results)
	}()

	var (
		allRecords []Record
		firstErr   error
	)

	for result := range results {
		if result.err != nil {
			if firstErr == nil {
				firstErr = result.err
				cancel()
			}
			continue
		}
		allRecords = append(allRecords, result.records...)
	}

	if producerErr := <-producerErrCh; producerErr != nil && firstErr == nil {
		firstErr = producerErr
	}

	if firstErr != nil {
		return nil, firstErr
	}

	return allRecords, nil
}

func produceFrames(ctx context.Context, framesDir, sourceFilename string, fps int, jobs chan<- FrameTask) error {
	entries, err := os.ReadDir(framesDir)
	if err != nil {
		return fmt.Errorf("read frames dir: %w", err)
	}

	sort.Slice(entries, func(i, j int) bool {
		return entries[i].Name() < entries[j].Name()
	})

	frameIndex := 0
	for _, entry := range entries {
		if entry.IsDir() {
			continue
		}

		name := entry.Name()
		if !isImageFile(name) {
			continue
		}

		frame := FrameTask{
			Path:           filepath.Join(framesDir, name),
			Filename:       sourceFilename,
			FrameTimestamp: strconv.FormatInt(frameTimestamp(frameIndex, fps), 10),
		}

		select {
		case <-ctx.Done():
			return ctx.Err()
		case jobs <- frame:
			frameIndex++
		}
	}

	return nil
}

func frameTimestamp(index, fps int) int64 {
	if fps <= 0 {
		fps = 1
	}
	return int64(index) * int64(time.Second/time.Millisecond) / int64(fps)
}

func isImageFile(name string) bool {
	ext := strings.ToLower(filepath.Ext(name))
	switch ext {
	case ".jpg", ".jpeg", ".png", ".bmp", ".webp":
		return true
	default:
		return false
	}
}

func (s *VideoOrchestratorService) worker(ctx context.Context, jobs <-chan FrameTask, results chan<- workerResult) {
	for {
		select {
		case <-ctx.Done():
			return
		case frame, ok := <-jobs:
			if !ok {
				return
			}

			records, err := s.mlClient.PredictFrame(ctx, frame)
			outcome := workerResult{
				records: records,
				err:     err,
			}

			select {
			case <-ctx.Done():
				return
			case results <- outcome:
			}
		}
	}
}

func (c *HTTPMLClient) PredictFrame(ctx context.Context, frame FrameTask) ([]Record, error) {
	var lastErr error

	for attempt := 0; attempt <= c.RetryCount; attempt++ {
		records, err := c.predictFrameOnce(ctx, frame)
		if err == nil {
			return records, nil
		}

		lastErr = err
		if attempt == c.RetryCount || !isRetryable(err) {
			break
		}

		wait := c.RetryDelay * time.Duration(attempt+1)
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return nil, ctx.Err()
		case <-timer.C:
		}
	}

	return nil, fmt.Errorf("predict frame %s: %w", filepath.Base(frame.Path), lastErr)
}

func (c *HTTPMLClient) Warmup(ctx context.Context) error {
	var lastErr error

	for attempt := 0; attempt <= c.RetryCount; attempt++ {
		err := c.warmupOnce(ctx)
		if err == nil {
			return nil
		}

		lastErr = err
		if attempt == c.RetryCount || !isRetryable(err) {
			break
		}

		wait := c.RetryDelay * time.Duration(attempt+1)
		timer := time.NewTimer(wait)
		select {
		case <-ctx.Done():
			timer.Stop()
			return ctx.Err()
		case <-timer.C:
		}
	}

	return fmt.Errorf("warmup ml service: %w", lastErr)
}

func (c *HTTPMLClient) predictFrameOnce(ctx context.Context, frame FrameTask) ([]Record, error) {
	body, contentType, err := buildMultipartBody(frame)
	if err != nil {
		return nil, fmt.Errorf("build multipart body: %w", err)
	}

	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/predict", body)
	if err != nil {
		return nil, fmt.Errorf("create request: %w", err)
	}
	req.Header.Set("Content-Type", contentType)

	resp, err := c.Client.Do(req)
	if err != nil {
		return nil, fmt.Errorf("send request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		payload, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return nil, &statusError{
			Code: resp.StatusCode,
			Body: strings.TrimSpace(string(payload)),
		}
	}

	records, err := decodeMLResponse(resp.Body, frame)
	if err != nil {
		return nil, fmt.Errorf("decode ml response: %w", err)
	}

	return records, nil
}

func (c *HTTPMLClient) warmupOnce(ctx context.Context) error {
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, c.BaseURL+"/warmup", nil)
	if err != nil {
		return fmt.Errorf("create warmup request: %w", err)
	}

	resp, err := c.Client.Do(req)
	if err != nil {
		return fmt.Errorf("send warmup request: %w", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		payload, _ := io.ReadAll(io.LimitReader(resp.Body, 8192))
		return &statusError{
			Code: resp.StatusCode,
			Body: strings.TrimSpace(string(payload)),
		}
	}

	return nil
}

func buildMultipartBody(frame FrameTask) (*bytes.Buffer, string, error) {
	file, err := os.Open(frame.Path)
	if err != nil {
		return nil, "", fmt.Errorf("open frame file: %w", err)
	}
	defer file.Close()

	body := &bytes.Buffer{}
	writer := multipart.NewWriter(body)

	part, err := writer.CreateFormFile("file", filepath.Base(frame.Path))
	if err != nil {
		return nil, "", fmt.Errorf("create file part: %w", err)
	}

	if _, err := io.Copy(part, file); err != nil {
		return nil, "", fmt.Errorf("copy frame bytes: %w", err)
	}

	if err := writer.WriteField("filename", frame.Filename); err != nil {
		return nil, "", fmt.Errorf("write filename field: %w", err)
	}
	if err := writer.WriteField("frame_timestamp", frame.FrameTimestamp); err != nil {
		return nil, "", fmt.Errorf("write frame timestamp field: %w", err)
	}

	if err := writer.Close(); err != nil {
		return nil, "", fmt.Errorf("close multipart writer: %w", err)
	}

	return body, writer.FormDataContentType(), nil
}

func decodeMLResponse(reader io.Reader, frame FrameTask) ([]Record, error) {
	decoder := json.NewDecoder(reader)
	decoder.UseNumber()

	var payload any
	if err := decoder.Decode(&payload); err != nil {
		return nil, fmt.Errorf("decode json payload: %w", err)
	}

	items, err := extractResultItems(payload)
	if err != nil {
		return nil, fmt.Errorf("extract result items: %w", err)
	}

	records := make([]Record, 0, len(items))
	for _, item := range items {
		records = append(records, normalizeRecord(item, frame))
	}

	return records, nil
}

func extractResultItems(payload any) ([]map[string]any, error) {
	switch data := payload.(type) {
	case map[string]any:
		rawResults, ok := data["results"]
		if !ok {
			return nil, errors.New("results key is missing")
		}
		return convertResultSlice(rawResults)
	case []any:
		return convertResultSlice(data)
	default:
		return nil, fmt.Errorf("unsupported payload type %T", payload)
	}
}

func convertResultSlice(raw any) ([]map[string]any, error) {
	entries, ok := raw.([]any)
	if !ok {
		return nil, fmt.Errorf("results is not an array: %T", raw)
	}

	result := make([]map[string]any, 0, len(entries))
	for _, entry := range entries {
		item, ok := entry.(map[string]any)
		if !ok {
			return nil, fmt.Errorf("result item is not an object: %T", entry)
		}
		result = append(result, item)
	}

	return result, nil
}

func normalizeRecord(item map[string]any, frame FrameTask) Record {
	record := make(Record, len(csvColumns))
	for _, column := range csvColumns {
		if value, ok := item[column]; ok {
			record[column] = stringifyValue(value)
		}
	}

	if _, ok := record["filename"]; !ok {
		record["filename"] = frame.Filename
	}
	if _, ok := record["frame_timestamp"]; !ok {
		record["frame_timestamp"] = frame.FrameTimestamp
	}

	return record
}

func stringifyValue(value any) string {
	switch v := value.(type) {
	case nil:
		return "нет"
	case string:
		return strings.TrimSpace(v)
	case json.Number:
		return v.String()
	case float64:
		return strconv.FormatFloat(v, 'f', -1, 64)
	case float32:
		return strconv.FormatFloat(float64(v), 'f', -1, 32)
	case int:
		return strconv.Itoa(v)
	case int64:
		return strconv.FormatInt(v, 10)
	case int32:
		return strconv.FormatInt(int64(v), 10)
	case bool:
		return strconv.FormatBool(v)
	default:
		return strings.TrimSpace(fmt.Sprint(v))
	}
}

func isRetryable(err error) bool {
	if err == nil {
		return false
	}

	if errors.Is(err, context.Canceled) || errors.Is(err, context.DeadlineExceeded) {
		return false
	}

	var netErr net.Error
	if errors.As(err, &netErr) {
		return true
	}

	var httpErr *statusError
	if errors.As(err, &httpErr) {
		return httpErr.Code >= 500 || httpErr.Code == http.StatusTooManyRequests
	}

	return false
}

func DeduplicateRecords(records []Record) []Record {
	type indexedRecord struct {
		key    string
		record Record
	}

	ordered := make([]indexedRecord, 0, len(records))
	byKey := make(map[string]Record, len(records))

	for idx, record := range records {
		key := recordKey(record, idx)
		if existing, ok := byKey[key]; ok {
			byKey[key] = mergePreferredRecord(existing, record)
			continue
		}
		cloned := cloneRecord(record)
		byKey[key] = cloned
		ordered = append(ordered, indexedRecord{key: key, record: cloned})
	}

	result := make([]Record, 0, len(ordered))
	for _, entry := range ordered {
		result = append(result, byKey[entry.key])
	}

	sort.Slice(result, func(i, j int) bool {
		leftTimestamp := parseInt64(result[i]["frame_timestamp"])
		rightTimestamp := parseInt64(result[j]["frame_timestamp"])
		if leftTimestamp != rightTimestamp {
			return leftTimestamp < rightTimestamp
		}
		leftID := strings.ToLower(primaryIdentity(result[i]))
		rightID := strings.ToLower(primaryIdentity(result[j]))
		if leftID != rightID {
			return leftID < rightID
		}
		return strings.ToLower(result[i]["filename"]) < strings.ToLower(result[j]["filename"])
	})

	return result
}

func recordKey(record Record, index int) string {
	if barcode := cleanIdentity(record["barcode"]); barcode != "" {
		return "barcode:" + barcode
	}
	if sku := cleanIdentity(record["id_sku"]); sku != "" {
		return "id_sku:" + sku
	}
	parts := []string{
		record["filename"],
		record["frame_timestamp"],
		record["x_min"],
		record["y_min"],
		record["x_max"],
		record["y_max"],
	}
	return fmt.Sprintf("fallback:%d:%s", index, strings.Join(parts, "|"))
}

func primaryIdentity(record Record) string {
	if barcode := cleanIdentity(record["barcode"]); barcode != "" {
		return barcode
	}
	if sku := cleanIdentity(record["id_sku"]); sku != "" {
		return sku
	}
	return record["filename"] + "|" + record["frame_timestamp"]
}

func cleanIdentity(value string) string {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" || strings.EqualFold(trimmed, "нет") {
		return ""
	}
	return trimmed
}

func mergePreferredRecord(left, right Record) Record {
	leftScore := meaningfulFields(left)
	rightScore := meaningfulFields(right)

	var preferred Record
	var fallback Record
	if rightScore > leftScore {
		preferred = cloneRecord(right)
		fallback = left
	} else {
		preferred = cloneRecord(left)
		fallback = right
	}

	for _, column := range csvColumns {
		current, ok := preferred[column]
		if ok && current != "" && !strings.EqualFold(strings.TrimSpace(current), "нет") {
			continue
		}
		if value, ok := fallback[column]; ok {
			preferred[column] = value
		}
	}

	return preferred
}

func meaningfulFields(record Record) int {
	count := 0
	for _, column := range csvColumns {
		value, ok := record[column]
		if !ok {
			continue
		}
		trimmed := strings.TrimSpace(value)
		if trimmed == "" || strings.EqualFold(trimmed, "нет") {
			continue
		}
		count++
	}
	return count
}

func cloneRecord(record Record) Record {
	cloned := make(Record, len(record))
	for key, value := range record {
		cloned[key] = value
	}
	return cloned
}

func EncodeCSV(records []Record) ([]byte, error) {
	buffer := &bytes.Buffer{}
	writer := csv.NewWriter(buffer)

	if err := writer.Write(csvColumns); err != nil {
		return nil, fmt.Errorf("write csv header: %w", err)
	}

	for _, record := range records {
		row := make([]string, 0, len(csvColumns))
		for _, column := range csvColumns {
			value, ok := record[column]
			if !ok {
				row = append(row, "нет")
				continue
			}
			row = append(row, value)
		}
		if err := writer.Write(row); err != nil {
			return nil, fmt.Errorf("write csv row: %w", err)
		}
	}

	writer.Flush()
	if err := writer.Error(); err != nil {
		return nil, fmt.Errorf("flush csv writer: %w", err)
	}

	return buffer.Bytes(), nil
}

func parseInt64(value string) int64 {
	trimmed := strings.TrimSpace(value)
	if trimmed == "" || strings.EqualFold(trimmed, "нет") {
		return 0
	}
	parsed, err := strconv.ParseInt(trimmed, 10, 64)
	if err != nil {
		return 0
	}
	return parsed
}

func writeJSON(w http.ResponseWriter, status int, payload any) {
	w.Header().Set("Content-Type", "application/json; charset=utf-8")
	w.WriteHeader(status)
	if err := json.NewEncoder(w).Encode(payload); err != nil {
		log.Printf("encode json response: %v", err)
	}
}

func finalizeRecords(records []Record) []Record {
	output := make([]Record, 0, len(records))
	for _, record := range records {
		normalized := make(Record, len(csvColumns))
		for _, column := range csvColumns {
			value, ok := record[column]
			if !ok {
				normalized[column] = "нет"
				continue
			}
			if value == "" {
				normalized[column] = ""
				continue
			}
			normalized[column] = value
		}
		output = append(output, normalized)
	}
	return output
}

func withCORS(next http.Handler) http.Handler {
	return http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
		origin := r.Header.Get("Origin")
		if origin != "" {
			w.Header().Set("Access-Control-Allow-Origin", origin)
			w.Header().Set("Vary", "Origin")
			w.Header().Set("Access-Control-Allow-Headers", "Content-Type")
			w.Header().Set("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
		}
		next.ServeHTTP(w, r)
	})
}
