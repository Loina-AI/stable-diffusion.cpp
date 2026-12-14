#include "model/diffusion/sana.hpp"
#include "conditioning/llm_conditioner.h"
#include "model_build_context.h"
#include "model_definition.h"

static bool build_sana_sprint(const sd::model_builders::Context& ctx, const TokenizerConfig& tokenizers, sd::model_builders::CoreRunners& result) {
    const auto& tensor_storage_map = ctx.tensor_storage_map;
    const auto version             = ctx.version;
    const auto& weight_manager     = ctx.weight_manager;
    if (ctx.build_conditioner) {
        result.conditioner = sd::make_llm_conditioner(ctx.backends.runtime_backend(SDBackendModule::TE),
                                                      tensor_storage_map,
                                                      version,
                                                      false,
                                                      weight_manager,
                                                      tokenizers);
    }
    if (ctx.build_diffusion) {
        result.diffusion = std::make_shared<Sana::SanaRunner>(ctx.backends.runtime_backend(SDBackendModule::DIFFUSION),
                                                            tensor_storage_map,
                                                            "model.diffusion_model",
                                                            weight_manager);
    }
    return true;
}

const std::vector<ModelDefinition>& sana_sprint_definitions() {
    static const std::vector<ModelDefinition> definitions = [] {
        std::vector<ModelDefinition> result;
        {
            ModelDefinition definition;
            definition.version                        = VERSION_SANA_SPRINT;
            definition.geometry                       = {1, 32, 3};
            definition.name                           = "Sana Sprint";
            definition.id                             = "sana_sprint";
            definition.traits.is_dit                  = true;
            definition.traits.vae_kind                = ModelVAEKind::DC_AE;
            definition.sampling                       = {FLOW_PRED, INFINITY};
            definition.sampling.default_sample_method = SCM_SAMPLE_METHOD;
            definition.sampling.default_scheduler     = DISCRETE_SCHEDULER;
            definition.build                          = build_sana_sprint;
            result.push_back(std::move(definition));
        }
        return result;
    }();
    return definitions;
}
