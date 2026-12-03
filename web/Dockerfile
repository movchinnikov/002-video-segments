FROM node:22-alpine AS build
WORKDIR /app
COPY package.json ./
RUN npm install
COPY . .
# browser URLs (not container names)
ARG VITE_GATEWAY_URL=http://localhost:8100/graphql
ARG VITE_UPLOAD_URL=http://localhost:8101
ENV VITE_GATEWAY_URL=$VITE_GATEWAY_URL VITE_UPLOAD_URL=$VITE_UPLOAD_URL
RUN npm run build

FROM nginx:1.27-alpine
COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=build /app/dist /usr/share/nginx/html

