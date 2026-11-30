FROM node:22-alpine AS builder

WORKDIR /build
COPY nexus/web/package.json nexus/web/package-lock.json ./nexus/web/
RUN npm --prefix nexus/web ci --no-audit --no-fund
COPY nexus/mock/bundle ./nexus/mock/bundle
COPY nexus/web/index.html nexus/web/tsconfig.json nexus/web/vite.config.ts ./nexus/web/
COPY nexus/web/src ./nexus/web/src
RUN npm --prefix nexus/web run build

FROM nginx:1.27-alpine

RUN rm -f /etc/nginx/conf.d/default.conf && \
    sed -i 's|/var/run/nginx.pid|/tmp/nginx.pid|' /etc/nginx/nginx.conf && \
    chown -R nginx:nginx /var/cache/nginx /var/log/nginx

COPY nexus/web/nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/nexus/web/dist /usr/share/nginx/html

USER nginx
EXPOSE 8080

CMD ["nginx", "-g", "daemon off;"]
