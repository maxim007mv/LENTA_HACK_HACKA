FROM golang:1.23-alpine AS build

WORKDIR /src
COPY . .
RUN go build -o /out/ingestion-api ./cmd/server

FROM alpine:3.20
WORKDIR /app
COPY --from=build /out/ingestion-api /app/ingestion-api
EXPOSE 8080
ENTRYPOINT ["/app/ingestion-api"]

