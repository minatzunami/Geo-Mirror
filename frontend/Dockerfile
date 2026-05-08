FROM node:20-alpine AS build
WORKDIR /app

COPY frontend/package*.json ./
RUN npm install

COPY frontend/ ./
ARG REACT_APP_GOOGLE_MAPS_API_KEY
ENV REACT_APP_GOOGLE_MAPS_API_KEY=${REACT_APP_GOOGLE_MAPS_API_KEY}
RUN npm run build

FROM nginx:1.27-alpine AS runtime

RUN apk add --no-cache openssl && mkdir -p /etc/nginx/certs

COPY frontend/nginx/default.conf /etc/nginx/conf.d/default.conf
COPY frontend/nginx/start-nginx.sh /usr/local/bin/start-nginx.sh
RUN chmod +x /usr/local/bin/start-nginx.sh
COPY --from=build /app/build /usr/share/nginx/html

EXPOSE 3000
CMD ["/usr/local/bin/start-nginx.sh"]
