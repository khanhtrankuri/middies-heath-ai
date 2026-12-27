# Frontend (Vinext SSR) and the Caddy edge proxy, built from one context.
#   docker build --target web  -t medai-web  .
#   docker build --target edge -t medai-edge .
# docker-compose.yml builds both; see deploy/DOCKER.md.

# ---------- build the Next.js/Vinext app ----------
FROM node:22.13-bookworm-slim AS web-build
WORKDIR /srv/web
ENV NEXT_TELEMETRY_DISABLED=1 \
    WRANGLER_SEND_METRICS=false \
    WRANGLER_WRITE_LOGS=false
COPY package.json package-lock.json .npmrc ./
RUN npm ci --no-audit --no-fund
COPY . .
# "/" makes the browser call the API on the same origin (Caddy routes /api).
ARG NEXT_PUBLIC_MEDDIES_API_URL=/
ENV NEXT_PUBLIC_MEDDIES_API_URL=${NEXT_PUBLIC_MEDDIES_API_URL}
RUN npx vinext build

# ---------- runtime: vinext start ----------
FROM node:22.13-bookworm-slim AS web
WORKDIR /srv/web
ENV NODE_ENV=production \
    PORT=3000 \
    NEXT_TELEMETRY_DISABLED=1
COPY --from=web-build --chown=node:node /srv/web/package.json ./
COPY --from=web-build --chown=node:node /srv/web/node_modules ./node_modules
COPY --from=web-build --chown=node:node /srv/web/dist ./dist
USER node
EXPOSE 3000
HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD node -e "fetch('http://127.0.0.1:3000/').then(r=>process.exit(r.ok?0:1)).catch(()=>process.exit(1))"
CMD ["node", "node_modules/vinext/dist/cli.js", "start", "--hostname", "0.0.0.0"]

# ---------- edge: Caddy with the rate_limit plugin + static assets ----------
FROM caddy:2.8.4-builder AS caddy-build
RUN xcaddy build --with github.com/mholt/caddy-ratelimit

FROM caddy:2.8.4 AS edge
COPY --from=caddy-build /usr/bin/caddy /usr/bin/caddy
COPY deploy/Caddyfile /etc/caddy/Caddyfile
COPY --from=web-build /srv/web/dist/client /srv/medai/dist/client
ENV MEDDIES_STATIC_ROOT=/srv/medai/dist/client
RUN mkdir -p /var/log/caddy
