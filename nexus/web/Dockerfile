FROM node:22-alpine AS builder

ARG VITE_API_BASE_URL=""
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL} \
    VITE_DEFAULT_DATA_MODE=api \
    VITE_ALLOW_DEMO_MODE=false

WORKDIR /build
COPY nexus/web/package.json nexus/web/package-lock.json ./nexus/web/
RUN npm --prefix nexus/web ci --no-audit --no-fund
# Keep mock JSON present solely for strict `tsc` typechecking of demo loader;
# Vite tree-shaking purges it completely when VITE_ALLOW_DEMO_MODE=false.
COPY nexus/mock/bundle ./nexus/mock/bundle
COPY nexus/web/index.html nexus/web/tsconfig.json nexus/web/vite.config.ts ./nexus/web/
COPY nexus/web/public ./nexus/web/public
COPY nexus/web/src ./nexus/web/src
RUN npm --prefix nexus/web run build && \
    node -e "const fs=require('fs'),p=require('path'),d='/build/nexus/web/dist/assets'; \
      const files=fs.readdirSync(d).filter(f=>f.endsWith('.js')); \
      if(!files.length) throw new Error('No built JS assets found'); \
      for(const f of files){const t=fs.readFileSync(p.join(d,f),'utf8'); \
        for(const m of ['0.945336','N1 MOCK BUNDLE','mock/bundle']){if(t.includes(m)) throw new Error('Mock marker leaked into prod bundle: '+f+': '+m);} \
      }"

FROM nginx:1.27-alpine

RUN rm -f /etc/nginx/conf.d/default.conf && \
    sed -i -E 's|pid[[:space:]]+[^;]+;|pid /tmp/nginx.pid;|' /etc/nginx/nginx.conf && \
    grep -q 'pid /tmp/nginx.pid;' /etc/nginx/nginx.conf && \
    chown -R nginx:nginx /var/cache/nginx /var/log/nginx

COPY nexus/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/nexus/web/dist /usr/share/nginx/html

USER nginx
EXPOSE 8080

CMD ["nginx", "-g", "daemon off;"]
